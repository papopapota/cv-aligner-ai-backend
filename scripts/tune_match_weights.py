from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

METRIC_FIELDS = (
    "original_ic",
    "optimized_ic",
    "original_variance_score",
    "optimized_variance_score",
    "original_gap_score",
    "optimized_gap_score",
    "writer_attempts",
)


@dataclass(frozen=True)
class WeightConfig:
    name: str
    ncos: float
    ntfidf: float
    neuc: float

    def env(self) -> dict[str, str]:
        return {
            "MATCH_WEIGHT_NCOS": f"{self.ncos:.10f}",
            "MATCH_WEIGHT_NTFIDF": f"{self.ntfidf:.10f}",
            "MATCH_WEIGHT_NEUC": f"{self.neuc:.10f}",
        }


DEFAULT_CONFIGS: tuple[WeightConfig, ...] = (
    WeightConfig("baseline", 0.60, 0.35, 0.05),
    WeightConfig("semantic", 0.75, 0.15, 0.10),
    WeightConfig("balanced", 0.50, 0.40, 0.10),
    WeightConfig("lexical", 0.40, 0.50, 0.10),
    WeightConfig("euclidean", 0.45, 0.20, 0.35),
)


@dataclass(frozen=True)
class CVTarget:
    cv_id: str
    label: str


@dataclass
class CVSummary:
    cv_id: str
    label: str
    successful: int
    failed: int
    metrics: dict[str, dict[str, float]]
    pass_rate: float
    variance_ok_rate: float
    runs: list[dict[str, Any]]


@dataclass
class ConfigSummary:
    config: WeightConfig
    successful: int
    failed: int
    metrics: dict[str, dict[str, float]]
    pass_rate: float
    variance_ok_rate: float
    runs: list[dict[str, Any]]
    per_cv: list[CVSummary]


class OptimizeHTTPError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prueba combinaciones de pesos MATCH_WEIGHT_* "
            "contra el endpoint de optimización."
        ),
    )
    parser.add_argument(
        "--cv-id",
        action="append",
        help="UUID del CV. Repetible. Requerido salvo con --from-report.",
    )
    parser.add_argument(
        "--cvs-file",
        type=Path,
        help="JSON con CVs: [{'cv_id':'...','label':'muy_bueno'}, ...].",
    )
    parser.add_argument(
        "--job-description-file",
        type=Path,
        help="Archivo de texto con la descripción del puesto.",
    )
    parser.add_argument(
        "--token",
        help="Bearer token. Se recomienda usar AUTH_TOKEN o --token-file.",
    )
    parser.add_argument("--token-file", type=Path, help="Archivo que contiene el Bearer token.")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Directorio con compose.yaml.",
    )
    parser.add_argument("--service", default="api", help="Servicio de Compose que ejecuta la app.")
    parser.add_argument("--host-port", type=int, default=18080, help="Puerto local publicado.")
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Llamadas por CV por configuración.",
    )
    parser.add_argument("--configs", type=Path, help="JSON con configuraciones personalizadas.")
    parser.add_argument(
        "--from-report",
        type=Path,
        help="Regenera el ranking desde un JSON previo, sin Docker ni HTTP.",
    )
    parser.add_argument(
        "--variance-threshold",
        type=float,
        help="Umbral de varianza. Default: AUDIT_VARIANCE_THRESHOLD o 0.45.",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Timeout HTTP por llamada.")
    parser.add_argument(
        "--start-timeout",
        type=float,
        default=120.0,
        help="Timeout del healthcheck.",
    )
    parser.add_argument(
        "--output",
        default="weight-tuning-report",
        help="Prefijo de los reportes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Imprime los comandos sin ejecutarlos.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Muestra los resultados crudos por llamada.",
    )
    return parser


def load_job_description(path: Path) -> str:
    description = path.read_text(encoding="utf-8").strip()
    if not description:
        raise ValueError(f"El archivo de oferta está vacío: {path}")
    return description


def load_configs(path: Path | None) -> list[WeightConfig]:
    if path is None:
        return list(DEFAULT_CONFIGS)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path} debe contener una lista no vacía de configuraciones.")
    configs: list[WeightConfig] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"config #{index}: cada entrada debe ser un objeto JSON.")
        try:
            configs.append(
                WeightConfig(
                    name=str(item["name"]),
                    ncos=float(item["ncos"]),
                    ntfidf=float(item["ntfidf"]),
                    neuc=float(item["neuc"]),
                ),
            )
        except KeyError as exc:
            raise ValueError(f"config #{index}: falta la clave {exc.args[0]}.") from None
        except (TypeError, ValueError) as exc:
            raise ValueError(f"config #{index}: valores numéricos inválidos ({exc}).") from None
    return configs


def load_cvs(args: argparse.Namespace) -> list[CVTarget]:
    targets: list[CVTarget] = []
    if args.cvs_file:
        raw = json.loads(args.cvs_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{args.cvs_file} debe contener una lista no vacía de CVs.")
        for index, item in enumerate(raw, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"cv #{index}: cada entrada debe ser un objeto JSON.")
            cv_id = str(item.get("cv_id", "")).strip()
            label = str(item.get("label", "")).strip() or f"cv-{index}"
            if not cv_id:
                raise ValueError(f"cv #{index}: falta cv_id.")
            targets.append(CVTarget(cv_id=cv_id, label=label))
    for index, cv_id in enumerate(args.cv_id or [], start=len(targets) + 1):
        normalized = cv_id.strip()
        if not normalized:
            raise ValueError(f"--cv-id #{index}: valor vacío.")
        targets.append(CVTarget(cv_id=normalized, label=f"cv-{index}"))
    if not targets:
        raise ValueError("Falta --cv-id o --cvs-file (o usa --from-report).")
    seen_ids: set[str] = set()
    seen_labels: set[str] = set()
    for target in targets:
        if target.cv_id in seen_ids:
            raise ValueError(f"cv_id duplicado: {target.cv_id}")
        if target.label in seen_labels:
            raise ValueError(f"label duplicado: {target.label}")
        seen_ids.add(target.cv_id)
        seen_labels.add(target.label)
    return targets


def _recompute_metrics(
    runs: list[dict[str, Any]],
    variance_threshold: float,
) -> tuple[dict[str, dict[str, float]], float, float, int, int]:
    metrics: dict[str, dict[str, float]] = {}
    for field in METRIC_FIELDS:
        values = [
            float(run["metrics"][field])
            for run in runs
            if run.get("ok")
            and isinstance(run.get("metrics", {}).get(field), (int, float))
            and not isinstance(run["metrics"][field], bool)
        ]
        if not values:
            metrics[field] = {}
            continue
        metrics[field] = {
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    successful = sum(1 for run in runs if run.get("ok"))
    failed = len(runs) - successful
    within = sum(1 for run in runs if run.get("metrics", {}).get("is_within_threshold") is True)
    variance_ok = sum(
        1
        for run in runs
        if run.get("ok")
        and isinstance(
            run.get("metrics", {}).get("optimized_variance_score"),
            (int, float),
        )
        and run["metrics"]["optimized_variance_score"] <= variance_threshold
    )
    pass_rate = within / len(runs) if runs else 0.0
    variance_ok_rate = variance_ok / len(runs) if runs else 0.0
    return metrics, pass_rate, variance_ok_rate, successful, failed


def _summarize_cv(
    cv: CVTarget,
    runs: list[dict[str, Any]],
    variance_threshold: float,
) -> CVSummary:
    metrics, pass_rate, variance_ok_rate, successful, failed = _recompute_metrics(
        runs, variance_threshold
    )
    return CVSummary(
        cv_id=cv.cv_id,
        label=cv.label,
        successful=successful,
        failed=failed,
        metrics=metrics,
        pass_rate=pass_rate,
        variance_ok_rate=variance_ok_rate,
        runs=runs,
    )


def _aggregate_metrics(per_cv: list[CVSummary]) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for field in METRIC_FIELDS:
        means = [
            cv.metrics[field]["mean"]
            for cv in per_cv
            if cv.successful and cv.metrics.get(field, {}).get("mean") is not None
        ]
        if not means:
            metrics[field] = {}
            continue
        metrics[field] = {
            "mean": statistics.fmean(means),
            "median": statistics.median(means),
            "min": min(means),
            "max": max(means),
            "stdev": statistics.stdev(means) if len(means) > 1 else 0.0,
        }
    return metrics


def summarize(
    config: WeightConfig,
    cvs: list[CVTarget],
    runs: list[dict[str, Any]],
    variance_threshold: float,
) -> ConfigSummary:
    per_cv: list[CVSummary] = []
    for cv in cvs:
        cv_runs = [run for run in runs if run.get("cv_id") == cv.cv_id]
        per_cv.append(_summarize_cv(cv, cv_runs, variance_threshold))
    active = [cv for cv in per_cv if cv.successful]
    return ConfigSummary(
        config=config,
        successful=sum(cv.successful for cv in per_cv),
        failed=sum(cv.failed for cv in per_cv),
        metrics=_aggregate_metrics(per_cv),
        pass_rate=statistics.fmean([cv.pass_rate for cv in active]) if active else 0.0,
        variance_ok_rate=(
            statistics.fmean([cv.variance_ok_rate for cv in active]) if active else 0.0
        ),
        runs=runs,
        per_cv=per_cv,
    )


def load_report(
    path: Path,
    variance_threshold: float,
) -> tuple[list[ConfigSummary], int, list[CVTarget]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_summaries = payload.get("summaries")
    if not isinstance(raw_summaries, list) or not raw_summaries:
        raise ValueError(f"{path} no contiene resúmenes reutilizables.")
    raw_cvs = payload.get("cvs")
    if not isinstance(raw_cvs, list) or not raw_cvs:
        raw_cvs = [{"cv_id": payload.get("cv_id", "unknown"), "label": "cv"}]
    cvs = [CVTarget(str(item.get("cv_id", "")), str(item.get("label", "cv"))) for item in raw_cvs]
    summaries: list[ConfigSummary] = []
    for index, item in enumerate(raw_summaries, start=1):
        try:
            config = WeightConfig(**item["config"])
            runs = item["runs"]
            for run in runs:
                run.setdefault("cv_id", cvs[0].cv_id)
                run.setdefault("label", cvs[0].label)
            raw_per_cv = item.get("per_cv")
            if isinstance(raw_per_cv, list) and raw_per_cv:
                per_cv = []
                for cv_item in raw_per_cv:
                    cv = CVTarget(str(cv_item["cv_id"]), str(cv_item.get("label", "cv")))
                    cv_runs = [run for run in runs if run.get("cv_id") == cv.cv_id]
                    if "metrics" in cv_item and "successful" in cv_item:
                        per_cv.append(
                            CVSummary(
                                cv_id=cv.cv_id,
                                label=cv.label,
                                successful=int(cv_item["successful"]),
                                failed=int(cv_item["failed"]),
                                metrics=cv_item["metrics"],
                                pass_rate=float(cv_item.get("pass_rate", 0.0)),
                                variance_ok_rate=float(cv_item.get("variance_ok_rate", 0.0)),
                                runs=cv_item.get("runs", cv_runs),
                            )
                        )
                    else:
                        per_cv.append(_summarize_cv(cv, cv_runs, variance_threshold))
            else:
                per_cv = [
                    _summarize_cv(
                        cv,
                        [r for r in runs if r.get("cv_id") == cv.cv_id],
                        variance_threshold,
                    )
                    for cv in cvs
                ]
            active = [cv for cv in per_cv if cv.successful]
            summaries.append(
                ConfigSummary(
                    config=config,
                    successful=sum(cv.successful for cv in per_cv),
                    failed=sum(cv.failed for cv in per_cv),
                    metrics=_aggregate_metrics(per_cv),
                    pass_rate=(
                        statistics.fmean([cv.pass_rate for cv in active]) if active else 0.0
                    ),
                    variance_ok_rate=(
                        statistics.fmean([cv.variance_ok_rate for cv in active])
                        if active
                        else 0.0
                    ),
                    runs=runs,
                    per_cv=per_cv,
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"resumen #{index} inválido en {path}: {exc}") from None
    return summaries, int(payload.get("runs_per_config", 0)), cvs


def validate_config(config: WeightConfig) -> None:
    if not config.name.strip():
        raise ValueError("El nombre de la configuración no puede estar vacío.")
    for field, value in (
        ("ncos", config.ncos),
        ("ntfidf", config.ntfidf),
        ("neuc", config.neuc),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{config.name}: {field}={value} debe estar entre 0 y 1.")
    total = config.ncos + config.ntfidf + config.neuc
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{config.name}: los pesos suman {total:.6f}, deben sumar 1.")


def resolve_token(args: argparse.Namespace) -> str:
    if args.token_file:
        token = args.token_file.read_text(encoding="utf-8").strip()
        if token:
            return token
    if args.token and args.token.strip():
        return args.token.strip()
    token = os.environ.get("AUTH_TOKEN", "").strip()
    if token:
        return token
    raise ValueError("Falta el token: define AUTH_TOKEN, usa --token-file o --token.")


def resolve_variance_threshold(args: argparse.Namespace) -> float:
    if args.variance_threshold is not None:
        threshold = args.variance_threshold
    else:
        threshold = float(os.environ.get("AUDIT_VARIANCE_THRESHOLD", "0.45"))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("El umbral de varianza debe estar entre 0 y 1.")
    return threshold


def build_compose_command(
    args: argparse.Namespace,
    config: WeightConfig,
    container_name: str,
) -> list[str]:
    command = [
        "docker",
        "compose",
        "-f",
        str(args.project_dir / "compose.yaml"),
        "run",
        "--rm",
        "-d",
        "-T",
        "--no-deps",
        "--name",
        container_name,
        "-p",
        f"127.0.0.1:{args.host_port}:8000",
    ]
    for key, value in config.env().items():
        command.extend(["-e", f"{key}={value}"])
    command.append(args.service)
    return command


def stop_container(name: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", name],
        capture_output=True,
        text=True,
        check=False,
    )


def start_container(command: list[str], cwd: Path) -> None:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"docker compose run falló: {detail}")


def wait_for_health(name: str, base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "sin respuesta"
    while time.monotonic() < deadline:
        inspect = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            check=False,
        )
        if inspect.returncode == 0 and inspect.stdout.strip() == "false":
            raise RuntimeError("El contenedor terminó antes de responder /health.")
        if inspect.returncode != 0 and "no such" in inspect.stderr.lower():
            raise RuntimeError("El contenedor terminó antes de responder /health.")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError) as exc:
            last_error = str(exc)
        time.sleep(1.0)
    raise RuntimeError(f"/health no respondió en {timeout:.0f}s: {last_error}")


def call_optimize(
    base_url: str,
    cv_id: str,
    token: str,
    job_description: str,
    timeout: float,
) -> dict[str, Any]:
    url = f"{base_url}/api/v1/cvs/{cv_id}/optimize"
    body = json.dumps({"job_description": job_description}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise OptimizeHTTPError(exc.code, detail) from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"sin conexión con {base_url}: {exc.reason}") from None
    if not isinstance(payload, dict):
        raise RuntimeError("La respuesta de /optimize no es un objeto JSON.")
    return payload


def collect_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "metrics": {field: payload.get(field) for field in METRIC_FIELDS}
        | {"is_within_threshold": payload.get("is_within_threshold")},
        "optimized_per_dimension": payload.get("optimized_per_dimension", {}),
        "gap_report": payload.get("gap_report", ""),
    }





def mean_of(summary: ConfigSummary, field: str) -> float:
    return summary.metrics.get(field, {}).get("mean", float("inf"))


def rank_by_gates(summaries: list[ConfigSummary]) -> list[ConfigSummary]:
    successful = [summary for summary in summaries if summary.successful]
    passed = [summary for summary in successful if summary.pass_rate > 0.0]
    pool = passed or successful
    return sorted(
        pool,
        key=lambda summary: (
            -summary.pass_rate,
            mean_of(summary, "optimized_variance_score"),
            -mean_of(summary, "optimized_ic"),
            mean_of(summary, "writer_attempts"),
        ),
    )


def rank_quality(summaries: list[ConfigSummary]) -> list[ConfigSummary]:
    successful = [summary for summary in summaries if summary.successful]
    return sorted(
        successful,
        key=lambda summary: (
            mean_of(summary, "optimized_variance_score"),
            mean_of(summary, "optimized_gap_score"),
            mean_of(summary, "writer_attempts"),
        ),
    )


def formatted(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def print_report(
    summaries: list[ConfigSummary],
    gates_ranking: list[ConfigSummary],
    quality_ranking: list[ConfigSummary],
) -> None:
    header = (
        f"{'config':<12} {'ncos':>6} {'ntfidf':>7} {'neuc':>6} "
        f"{'ok':>3} {'ic':>8} {'var':>8} {'var_ok%':>7} "
        f"{'gap':>7} {'pass%':>6} {'intentos':>8}"
    )
    print()
    print(header)
    print("-" * len(header))
    for summary in summaries:
        print(
            f"{summary.config.name:<12} "
            f"{summary.config.ncos:>6.2f} "
            f"{summary.config.ntfidf:>7.2f} "
            f"{summary.config.neuc:>6.2f} "
            f"{summary.successful:>3} "
            f"{formatted(summary.metrics['optimized_ic'].get('mean')):>8} "
            f"{formatted(summary.metrics['optimized_variance_score'].get('mean')):>8} "
            f"{summary.variance_ok_rate * 100:>6.0f}% "
            f"{formatted(summary.metrics['optimized_gap_score'].get('mean')):>7} "
            f"{summary.pass_rate * 100:>5.0f}% "
            f"{formatted(summary.metrics['writer_attempts'].get('mean')):>8}",
        )
    cvs = summaries[0].per_cv if summaries else []
    if len(cvs) > 1:
        print()
        cv_header = (
            f"{'config':<12} {'cv':<14} {'ok':>5} {'ic':>8} {'var':>8} "
            f"{'gap':>7} {'pass%':>6} {'int':>5}"
        )
        print(cv_header)
        print("-" * len(cv_header))
        for summary in summaries:
            for cv in summary.per_cv:
                print(
                    f"{summary.config.name:<12} {cv.label:<14} "
                    f"{cv.successful}/{len(cv.runs):<3} "
                    f"{formatted(cv.metrics['optimized_ic'].get('mean')):>8} "
                    f"{formatted(cv.metrics['optimized_variance_score'].get('mean')):>8} "
                    f"{formatted(cv.metrics['optimized_gap_score'].get('mean')):>7} "
                    f"{cv.pass_rate * 100:>5.0f}% "
                    f"{formatted(cv.metrics['writer_attempts'].get('mean')):>5}",
                )
    print()
    if gates_ranking:
        names = ", ".join(summary.config.name for summary in gates_ranking)
        print(f"Ranking gates/IC: {names}")
        if gates_ranking[0].pass_rate == 0.0:
            print("Ningún config pasó el gate de IC; ese ranking es heurístico.")
    else:
        print("Ranking gates/IC: sin llamadas correctas.")
    if quality_ranking:
        names = ", ".join(summary.config.name for summary in quality_ranking)
        print(f"Ranking calidad (varianza/gap/intentos): {names}")
        print(f"Mejor por calidad: {quality_ranking[0].config.name}")
    else:
        print("Ranking calidad: sin llamadas correctas.")


def write_reports(
    args: argparse.Namespace,
    summaries: list[ConfigSummary],
    gates_ranking: list[ConfigSummary],
    quality_ranking: list[ConfigSummary],
    runs_per_cv: int,
    variance_threshold: float,
    cvs: list[CVTarget],
) -> None:
    generated_at = datetime.now(timezone.utc).isoformat()
    notes = [
        "El IC y pass_rate se calculan con los pesos evaluados; "
        "no son comparables entre configs.",
        "El ranking agregado usa la media de medias por CV (peso igual).",
        "El ranking de calidad usa métricas post-selección: varianza e intentos "
        "dependen del gate de IC; gap queda ligado al texto elegido.",
        "Mantener IC como contexto, no como criterio principal de comparación.",
    ]
    payload = {
        "generated_at": generated_at,
        "cvs": [asdict(cv) for cv in cvs],
        "cv_id": cvs[0].cv_id if len(cvs) == 1 else None,
        "runs_per_cv": runs_per_cv,
        "runs_per_config_total": runs_per_cv * len(cvs),
        "variance_threshold": variance_threshold,
        "service": args.service,
        "summaries": [asdict(summary) for summary in summaries],
        "ranking_gates_ic": [asdict(summary) for summary in gates_ranking],
        "ranking_quality": [asdict(summary) for summary in quality_ranking],
        "notes": notes,
    }
    json_path = Path(f"{args.output}.json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Reporte de pesos MATCH_WEIGHT",
        "",
        f"- Generado: {generated_at}",
        f"- CVs: {', '.join(f'`{cv.label}`' for cv in cvs)}",
        f"- Llamadas por CV/config: {runs_per_cv}",
        f"- Llamadas por config (total): {runs_per_cv * len(cvs)}",
        f"- Umbral de varianza: {variance_threshold:.2f}",
        "",
        "## Agregado por configuración",
        "",
        "| config | ncos | ntfidf | neuc | ok | IC | Var | VarOK% | Gap | Pass% | Intentos |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        lines.append(
            f"| {summary.config.name} | {summary.config.ncos:.2f} | "
            f"{summary.config.ntfidf:.2f} | {summary.config.neuc:.2f} | "
            f"{summary.successful}/{len(summary.runs)} | "
            f"{formatted(summary.metrics['optimized_ic'].get('mean'))} | "
            f"{formatted(summary.metrics['optimized_variance_score'].get('mean'))} | "
            f"{summary.variance_ok_rate * 100:.0f}% | "
            f"{formatted(summary.metrics['optimized_gap_score'].get('mean'))} | "
            f"{summary.pass_rate * 100:.0f}% | "
            f"{formatted(summary.metrics['writer_attempts'].get('mean'))} |",
        )
    if len(cvs) > 1:
        lines.extend(
            [
                "",
                "## Detalle por CV",
                "",
                "| config | cv | ok | IC | Var | Gap | Pass% | Intentos |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for summary in summaries:
            for cv in summary.per_cv:
                lines.append(
                    f"| {summary.config.name} | {cv.label} | "
                    f"{cv.successful}/{len(cv.runs)} | "
                    f"{formatted(cv.metrics['optimized_ic'].get('mean'))} | "
                    f"{formatted(cv.metrics['optimized_variance_score'].get('mean'))} | "
                    f"{formatted(cv.metrics['optimized_gap_score'].get('mean'))} | "
                    f"{cv.pass_rate * 100:.0f}% | "
                    f"{formatted(cv.metrics['writer_attempts'].get('mean'))} |",
                )
    for title, ranking in (
        ("Ranking gates/IC (heurístico)", gates_ranking),
        ("Ranking calidad (varianza/gap/intentos)", quality_ranking),
    ):
        lines.extend(["", f"## {title}", ""])
        if ranking:
            for position, summary in enumerate(ranking, start=1):
                lines.append(f"{position}. {summary.config.name}")
        else:
            lines.append("Sin resultados correctos.")
    lines.extend(["", "## Notas", ""])
    lines.extend(f"- {note}" for note in notes)
    lines.append("")
    Path(f"{args.output}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Reportes: {json_path} y {args.output}.md")


def print_dry_run(
    args: argparse.Namespace,
    configs: list[WeightConfig],
    cvs: list[CVTarget],
) -> None:
    print("dry-run: no se ejecuta Docker ni HTTP; el token no se muestra.")
    total = len(configs) * len(cvs) * args.runs
    print(f"CVs: {', '.join(f'{cv.label}={cv.cv_id}' for cv in cvs)}")
    print(f"Llamadas por CV/config: {args.runs} | Total: {total}")
    for index, config in enumerate(configs, start=1):
        name = f"cv-weight-tune-{os.getpid()}-{index}"
        print()
        print(f"[{index}] {config.name}: {config.env()}")
        print(shlex.join(build_compose_command(args, config, name)))
        for cv in cvs:
            print(
                f"  POST http://127.0.0.1:{args.host_port}/api/v1/cvs/{cv.cv_id}/optimize "
                f"[{cv.label}] x{args.runs}"
            )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        variance_threshold = resolve_variance_threshold(args)
        if args.from_report:
            if args.dry_run:
                raise ValueError("--dry-run no aplica con --from-report.")
            summaries, runs_per_cv, cvs = load_report(args.from_report, variance_threshold)
        else:
            if not args.job_description_file:
                raise ValueError("Falta --job-description-file (o usa --from-report).")
            cvs = load_cvs(args)
            configs = load_configs(args.configs)
            for config in configs:
                validate_config(config)
            if args.runs < 1:
                raise ValueError("--runs debe ser al menos 1.")
            if args.timeout <= 0 or args.start_timeout <= 0:
                raise ValueError("Los timeouts deben ser positivos.")
            if args.dry_run:
                print_dry_run(args, configs, cvs)
                return 0
            job_description = load_job_description(args.job_description_file)
            token = resolve_token(args)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.from_report:
        gates_ranking = rank_by_gates(summaries)
        quality_ranking = rank_quality(summaries)
        print_report(summaries, gates_ranking, quality_ranking)
        write_reports(
            args, summaries, gates_ranking, quality_ranking, runs_per_cv, variance_threshold, cvs
        )
        return 0

    base_url = f"http://127.0.0.1:{args.host_port}"
    summaries = []
    total_calls = len(configs) * len(cvs) * args.runs
    call_count = 0
    for index, config in enumerate(configs, start=1):
        container_name = f"cv-weight-tune-{os.getpid()}-{index}"
        runs: list[dict[str, Any]] = []
        stop_container(container_name)
        print(f"\n[{index}/{len(configs)}] {config.name}: {config.env()}")
        try:
            start_container(build_compose_command(args, config, container_name), args.project_dir)
            wait_for_health(container_name, base_url, args.start_timeout)
            for cv in cvs:
                for run_index in range(1, args.runs + 1):
                    call_count += 1
                    try:
                        payload = call_optimize(
                            base_url, cv.cv_id, token, job_description, args.timeout
                        )
                        detail = collect_metrics(payload)
                        runs.append(
                            {
                                "run": run_index,
                                "ok": True,
                                "cv_id": cv.cv_id,
                                "label": cv.label,
                                **detail,
                            }
                        )
                        metrics = detail["metrics"]
                        print(
                            f"  [{call_count}/{total_calls}] {cv.label} "
                            f"{run_index}/{args.runs} ic={metrics['optimized_ic']} "
                            f"var={metrics['optimized_variance_score']} "
                            f"gate={metrics['is_within_threshold']} "
                            f"intentos={metrics['writer_attempts']}",
                        )
                        if args.verbose:
                            print(json.dumps(detail, ensure_ascii=False))
                    except OptimizeHTTPError as exc:
                        if exc.status == 401:
                            print("ERROR: token inválido o expirado (HTTP 401).", file=sys.stderr)
                            return 1
                        runs.append(
                            {
                                "run": run_index,
                                "ok": False,
                                "cv_id": cv.cv_id,
                                "label": cv.label,
                                "error": str(exc),
                            }
                        )
                        print(
                            f"  [{call_count}/{total_calls}] {cv.label} "
                            f"{run_index}/{args.runs} ERROR {exc}"
                        )
                    except (OSError, RuntimeError, ValueError) as exc:
                        runs.append(
                            {
                                "run": run_index,
                                "ok": False,
                                "cv_id": cv.cv_id,
                                "label": cv.label,
                                "error": str(exc),
                            }
                        )
                        print(
                            f"  [{call_count}/{total_calls}] {cv.label} "
                            f"{run_index}/{args.runs} ERROR {exc}"
                        )
        except (OSError, RuntimeError) as exc:
            for cv in cvs:
                runs.append(
                    {"run": 0, "ok": False, "cv_id": cv.cv_id, "label": cv.label, "error": str(exc)}
                )
            print(f"  ERROR de arranque: {exc}", file=sys.stderr)
        finally:
            stop_container(container_name)
        summaries.append(summarize(config, cvs, runs, variance_threshold))

    gates_ranking = rank_by_gates(summaries)
    quality_ranking = rank_quality(summaries)
    print_report(summaries, gates_ranking, quality_ranking)
    write_reports(
        args, summaries, gates_ranking, quality_ranking, args.runs, variance_threshold, cvs
    )
    return 0 if any(summary.successful for summary in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())
