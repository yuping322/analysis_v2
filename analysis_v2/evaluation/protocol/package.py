from __future__ import annotations

import json
import pathlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, ClassVar

import numpy as np
import pandas as pd


@dataclass
class CandidatePackageManifest:
    batch_id: str
    source: str = "qsearch"
    created_at: str = ""
    universe: str = ""
    start_date: str = ""
    end_date: str = ""
    horizon: int = 1
    n_candidates: int = 0
    schema_version: str = "1.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()


@dataclass
class CandidatePackage:
    manifest: CandidatePackageManifest
    candidates: list[dict[str, Any]]
    factors_data: dict[str, dict[str, list]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": asdict(self.manifest),
            "candidates": self.candidates,
            "factors_data": self.factors_data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidatePackage:
        manifest = CandidatePackageManifest(**data["manifest"])
        return cls(
            manifest=manifest,
            candidates=data.get("candidates", []),
            factors_data=data.get("factors_data"),
        )


@dataclass
class CertificatePackage:
    batch_id: str
    certificates: list[dict[str, Any]]
    batch_report: dict[str, Any]
    manifest: CandidatePackageManifest | None = None
    evaluated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.evaluated_at:
            self.evaluated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "evaluated_at": self.evaluated_at,
            "certificates": self.certificates,
            "batch_report": self.batch_report,
            "manifest": asdict(self.manifest) if self.manifest else None,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CertificatePackage:
        manifest_data = data.get("manifest")
        manifest = CandidatePackageManifest(**manifest_data) if manifest_data else None
        return cls(
            batch_id=data["batch_id"],
            certificates=data.get("certificates", []),
            batch_report=data.get("batch_report", {}),
            manifest=manifest,
            evaluated_at=data.get("evaluated_at", ""),
            metadata=data.get("metadata", {}),
        )


class PackageIO:
    """File-protocol I/O for candidate and certificate packages.

    Schema:
      candidate_package/
        manifest.json       — metadata (batch_id, universe, horizon, etc.)
        candidates.json     — list of candidate dicts
        factors.parquet     — long-format factor values (trade_date, stock_code, factor_id, value)
                             …fallback: factors_data.json (wide-format, legacy)

      certificate_package/
        certificates.json   — list of certificate dicts
        batch_report.json   — summary counts & pass rate
        failed_reasons.parquet — (factor_id, reason) table for failed candidates
        package_info.json   — batch_id, evaluated_at, manifest snapshot
    """

    CANDIDATE_FILES: ClassVar[dict[str, str]] = {
        "manifest": "manifest.json",
        "candidates": "candidates.json",
        "factors_parquet": "factors.parquet",
    }
    CERTIFICATE_FILES: ClassVar[dict[str, str]] = {
        "certificates": "certificates.json",
        "batch_report": "batch_report.json",
        "failed_reasons": "failed_reasons.parquet",
    }

    # ── Candidate Package ──────────────────────────────────────────

    @classmethod
    def write_candidate_package(
        cls,
        package: CandidatePackage,
        directory: str | pathlib.Path,
    ) -> pathlib.Path:
        out = pathlib.Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / cls.CANDIDATE_FILES["manifest"]
        with manifest_path.open("w") as f:
            json.dump(asdict(package.manifest), f, indent=2, default=str)
        candidates_path = out / cls.CANDIDATE_FILES["candidates"]
        with candidates_path.open("w") as f:
            json.dump(package.candidates, f, indent=2, default=str)

        if package.factors_data:
            cls._write_factors_parquet(package.factors_data, out)
        return out

    @classmethod
    def read_candidate_package(
        cls,
        directory: str | pathlib.Path,
    ) -> CandidatePackage:
        inp = pathlib.Path(directory)
        manifest_path = inp / cls.CANDIDATE_FILES["manifest"]
        with manifest_path.open() as f:
            manifest = CandidatePackageManifest(**json.load(f))
        candidates_path = inp / cls.CANDIDATE_FILES["candidates"]
        with candidates_path.open() as f:
            candidates = json.load(f)

        factors_data = cls.load_factors_data(inp)
        return CandidatePackage(
            manifest=manifest,
            candidates=candidates,
            factors_data=factors_data,
        )

    @classmethod
    def _write_factors_parquet(
        cls,
        factors_data: dict[str, dict[str, list]],
        out_dir: pathlib.Path,
    ) -> None:
        """Convert wide-format factors_data dict → long-format parquet.

        Input:  {factor_name: {"index": [...], "columns": [...], "values": [[...]]}}
        Output: factors.parquet with columns [trade_date, stock_code, factor_id, value]
        """
        rows: list[dict] = []
        for factor_id, raw in factors_data.items():
            if not (isinstance(raw, dict) and "index" in raw and "columns" in raw):
                continue
            idx = raw["index"]
            cols = raw["columns"]
            vals = raw.get("values", [])
            for ri, date in enumerate(idx):
                for ci, stock in enumerate(cols):
                    v = vals[ri][ci] if ri < len(vals) and ci < len(vals[ri]) else None
                    if v is not None and not (isinstance(v, float) and np.isnan(v)):
                        rows.append(
                            {
                                "trade_date": date,
                                "stock_code": stock,
                                "factor_id": factor_id,
                                "value": v,
                            }
                        )
        if rows:
            df = pd.DataFrame(rows)
            parquet_path = out_dir / cls.CANDIDATE_FILES["factors_parquet"]
            df.to_parquet(parquet_path, index=False)

    # ── Certificate Package ────────────────────────────────────────

    @classmethod
    def write_certificate_package(
        cls,
        package: CertificatePackage,
        directory: str | pathlib.Path,
    ) -> pathlib.Path:
        out = pathlib.Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        data = package.to_dict()
        cert_path = out / cls.CERTIFICATE_FILES["certificates"]
        with cert_path.open("w") as f:
            json.dump(data["certificates"], f, indent=2, default=str)
        report_path = out / cls.CERTIFICATE_FILES["batch_report"]
        with report_path.open("w") as f:
            json.dump(data["batch_report"], f, indent=2, default=str)

        failed = [c for c in data["certificates"] if c.get("status") == "fail"]
        if failed:
            cls._write_failed_reasons(failed, out)

        meta = {
            "batch_id": package.batch_id,
            "evaluated_at": package.evaluated_at,
            "manifest": asdict(package.manifest) if package.manifest else None,
            "metadata": package.metadata,
        }
        info_path = out / "package_info.json"
        with info_path.open("w") as f:
            json.dump(meta, f, indent=2, default=str)
        return out

    @classmethod
    def read_certificate_package(
        cls,
        directory: str | pathlib.Path,
    ) -> CertificatePackage:
        inp = pathlib.Path(directory)
        cert_path = inp / cls.CERTIFICATE_FILES["certificates"]
        with cert_path.open() as f:
            certificates = json.load(f)
        report_path = inp / cls.CERTIFICATE_FILES["batch_report"]
        with report_path.open() as f:
            batch_report = json.load(f)
        meta_path = inp / "package_info.json"
        manifest = None
        metadata = {}
        batch_id = ""
        evaluated_at = ""
        if meta_path.exists():
            with meta_path.open() as f:
                meta = json.load(f)
            batch_id = meta.get("batch_id", "")
            evaluated_at = meta.get("evaluated_at", "")
            m = meta.get("manifest")
            if m:
                manifest = CandidatePackageManifest(**m)
            metadata = meta.get("metadata", {})
        return CertificatePackage(
            batch_id=batch_id,
            certificates=certificates,
            batch_report=batch_report,
            manifest=manifest,
            evaluated_at=evaluated_at,
            metadata=metadata,
        )

    # ── Factor data helpers ────────────────────────────────────────

    @classmethod
    def load_factors_data(
        cls,
        directory: str | pathlib.Path,
    ) -> dict[str, dict[str, list]] | None:
        """Load factor data from parquet (primary) or JSON (legacy fallback).

        Returns the wide-format dict: {factor_id: {"index":[], "columns":[], "values":[]}}
        """
        inp = pathlib.Path(directory)
        parquet_path = inp / cls.CANDIDATE_FILES["factors_parquet"]
        if parquet_path.exists():
            return cls._read_factors_parquet(parquet_path)
        json_path = inp / "factors_data.json"
        if json_path.exists():
            with json_path.open() as f:
                return json.load(f)
        return None

    @classmethod
    def load_failed_reasons(
        cls,
        directory: str | pathlib.Path,
    ) -> list[dict] | None:
        inp = pathlib.Path(directory)
        parquet_path = inp / cls.CERTIFICATE_FILES["failed_reasons"]
        if parquet_path.exists():
            # allowlisted: 单文件产物读取（package 自身 output 目录）
            df = pd.read_parquet(parquet_path)
            return df.to_dict(orient="records")
        return None

    @classmethod
    def _read_factors_parquet(
        cls,
        path: pathlib.Path,
    ) -> dict[str, dict[str, list]]:
        """Convert long-format parquet → wide-format dict for backward compat."""
        # allowlisted: 单文件产物读取（package 自身 output 目录）
        df = pd.read_parquet(path)
        result: dict[str, dict[str, list]] = {}
        for fid, grp in df.groupby("factor_id"):
            dates = sorted(grp["trade_date"].unique())
            stocks = sorted(grp["stock_code"].unique())
            pivot = grp.pivot_table(
                index="trade_date",
                columns="stock_code",
                values="value",
                aggfunc="first",
            )
            pivot = pivot.reindex(index=dates, columns=stocks)
            # 保留 NaN——一个因子在某天/某只股票缺值（退市、停牌、财务数据
            # 缺失）是合法状态，fillna(0) 把它变成一个"真实的 0"，会系统性
            # 拉偏覆盖率低的因子的 IC/分组收益计算（下游 _load_factors_data
            # 用 pd.DataFrame(...) 重建面板时，NaN 会被 IC/分组收益计算正确
            # 跳过，0 不会）。
            result[fid] = {
                "index": [str(d) for d in dates],
                "columns": list(stocks),
                "values": pivot.values.tolist(),
            }
        if not result:
            return result
        return result

    @classmethod
    def _write_failed_reasons(
        cls,
        failed_certificates: list[dict],
        out_dir: pathlib.Path,
    ) -> None:
        rows = []
        for c in failed_certificates:
            for reason in c.get("failure_reasons", []):
                rows.append(
                    {
                        "factor_id": c.get("factor_id", ""),
                        "factor_name": c.get("factor_name", ""),
                        "reason": reason,
                    }
                )
        if rows:
            df = pd.DataFrame(rows)
            parquet_path = out_dir / cls.CERTIFICATE_FILES["failed_reasons"]
            df.to_parquet(parquet_path, index=False)
