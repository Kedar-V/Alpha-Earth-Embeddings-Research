"""Overture Maps building footprint fetcher via DuckDB httpfs/spatial."""
from __future__ import annotations

from pathlib import Path

import duckdb

from ae_landuse.config import OVERTURE_S3_URI
from ae_landuse.fetch.base import BaseFetcher


class OvertureFetcher(BaseFetcher):
    """Fetches all Overture footprints touching each region box (+margin)."""

    def __init__(
        self,
        out_dir: Path,
        margin_deg: float = 0.003,
        s3_uri: str = OVERTURE_S3_URI,
        max_retries: int = 4,
    ) -> None:
        super().__init__(out_dir=out_dir, max_retries=max_retries)
        self.margin_deg = margin_deg
        self.s3_uri = s3_uri
        self._con: duckdb.DuckDBPyConnection | None = None

    def _connection(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            con = duckdb.connect()
            con.execute("INSTALL httpfs; LOAD httpfs;")
            con.execute("INSTALL spatial; LOAD spatial;")
            con.execute("SET s3_region='us-west-2';")
            con.execute("SET s3_access_key_id='';")
            con.execute("SET s3_secret_access_key='';")
            con.execute("SET enable_progress_bar=false;")
            self._con = con
        return self._con

    def target_path(self, region: str) -> Path:
        return self.out_dir / f"{region}.parquet"

    def fetch_region(self, region: str, bbox: tuple[float, float, float, float]) -> Path:
        x0, y0, x1, y1 = bbox
        mx0, my0, mx1, my1 = x0 - self.margin_deg, y0 - self.margin_deg, x1 + self.margin_deg, y1 + self.margin_deg
        sql = f"""
        SELECT
            id,
            class,
            subtype,
            ST_AsText(geometry) AS wkt,
            ST_X(ST_Centroid(geometry)) AS lon,
            ST_Y(ST_Centroid(geometry)) AS lat
        FROM read_parquet('{self.s3_uri}', hive_partitioning=1)
        WHERE bbox.xmax >= {mx0} AND bbox.xmin <= {mx1}
          AND bbox.ymax >= {my0} AND bbox.ymin <= {my1}
          AND geometry IS NOT NULL
        """
        df = self._connection().execute(sql).df()
        df["centroid_in_box"] = df["lon"].between(x0, x1) & df["lat"].between(y0, y1)
        dst = self.target_path(region)
        tmp = dst.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        tmp.replace(dst)
        return dst
