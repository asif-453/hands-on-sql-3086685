import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sqlalchemy
import os
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from tqdm import tqdm
import time

# ---------------- CONFIG ----------------
server = r"ICCSSQL02\UBS"
database = "USIPRDDB_DEMO"
dest_dir = r"G:\FastExport"      # Local SSD recommended
log_file = os.path.join(dest_dir, "export_log.txt")
chunk_size = 300_000
workers = 4                      # Adjust to CPU cores
max_retries = 3
incremental_column = None        # e.g., "LastUpdated" for incremental export
# ----------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Export SQL Server tables to Parquet files.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--table",
        metavar="SCHEMA.TABLE",
        help="Export a single table (e.g. dbo.Customers). Skips parallel execution.",
    )
    group.add_argument(
        "--tables",
        metavar="SCHEMA.TABLE",
        nargs="+",
        help="Export specific tables (e.g. dbo.Orders dbo.Products).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-export even if the Parquet file already exists.",
    )
    parser.add_argument(
        "--dest-dir",
        default=dest_dir,
        help=f"Destination directory for Parquet files (default: {dest_dir}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=workers,
        help=f"Thread pool size for parallel export (default: {workers}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=chunk_size,
        help=f"Rows per chunk (default: {chunk_size:,}).",
    )
    return parser.parse_args()


def make_engine(server, database):
    return sqlalchemy.create_engine(
        f"mssql+pyodbc://@{server}/{database}"
        "?driver=ODBC+Driver+17+for+SQL+Server"
        "&trusted_connection=yes",
        fast_executemany=True,
        pool_pre_ping=True,
    )


def write_log(log_path, message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a") as f:
        f.write(f"{timestamp} | {message}\n")


def export_table(row, engine, dest, log_path, overwrite, chunk_sz):
    schema = row["schema_name"]
    table = row["table_name"]
    full_table = f"[{schema}].[{table}]"
    file_path = os.path.join(dest, f"{schema}_{table}.parquet")

    if not overwrite and os.path.exists(file_path):
        write_log(log_path, f"SKIPPED: {full_table} (already exists)")
        return f"SKIPPED: {full_table}"

    for attempt in range(1, max_retries + 1):
        start_time = time.time()
        writer = None
        try:
            if incremental_column:
                checkpoint_file = os.path.join(dest, f"{schema}_{table}.checkpoint")
                last_export = 0
                if os.path.exists(checkpoint_file):
                    with open(checkpoint_file) as cp:
                        last_export = cp.read().strip()
                query = (
                    f"SELECT * FROM {full_table} "
                    f"WHERE [{incremental_column}] > '{last_export}'"
                )
            else:
                query = f"SELECT * FROM {full_table}"

            row_count = 0
            chunks = pd.read_sql(query, engine, chunksize=chunk_sz)

            for chunk in tqdm(chunks, desc=f"{schema}.{table}", unit="chunk", leave=False):
                arrow_table = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(file_path, arrow_table.schema, compression="snappy")
                writer.write_table(arrow_table)
                row_count += len(chunk)

            if writer:
                writer.close()
            elif row_count == 0:
                write_log(log_path, f"EMPTY: {full_table} — no rows exported")
                return f"EMPTY: {full_table}"

            # Save incremental checkpoint
            if incremental_column and row_count > 0:
                with open(checkpoint_file, "w") as cp:
                    cp.write(str(datetime.now().isoformat()))

            elapsed = round(time.time() - start_time, 2)
            msg = f"SUCCESS: {full_table} — {row_count:,} rows in {elapsed}s"
            write_log(log_path, msg)
            return msg

        except Exception as e:
            if writer:
                try:
                    writer.close()
                except Exception:
                    pass
                # Remove partial file so the next attempt starts clean
                if os.path.exists(file_path):
                    os.remove(file_path)

            write_log(log_path, f"ERROR: {full_table} attempt {attempt} — {e}")
            if attempt == max_retries:
                msg = f"FAILED: {full_table} after {max_retries} attempts"
                write_log(log_path, msg)
                return msg
            time.sleep(2 ** attempt)  # exponential back-off: 2s, 4s, 8s


def get_all_tables(engine):
    return pd.read_sql(
        """
        SELECT s.name AS schema_name, t.name AS table_name
        FROM sys.tables t
        JOIN sys.schemas s ON t.schema_id = s.schema_id
        WHERE t.is_ms_shipped = 0
        ORDER BY s.name, t.name
        """,
        engine,
    )


def parse_table_arg(table_str):
    """Convert 'schema.table' or '[schema].[table]' to a dict."""
    clean = table_str.replace("[", "").replace("]", "")
    if "." not in clean:
        raise argparse.ArgumentTypeError(
            f"Table '{table_str}' must be in SCHEMA.TABLE format."
        )
    schema, table = clean.split(".", 1)
    return {"schema_name": schema, "table_name": table}


def main():
    args = parse_args()
    output_dir = args.dest_dir
    log_path = os.path.join(output_dir, "export_log.txt")

    os.makedirs(output_dir, exist_ok=True)

    engine = make_engine(server, database)

    # ---- Determine which tables to export ----
    if args.table:
        rows = [parse_table_arg(args.table)]
        print(f"Exporting single table: {args.table}")
    elif args.tables:
        rows = [parse_table_arg(t) for t in args.tables]
        print(f"Exporting {len(rows)} table(s): {', '.join(args.tables)}")
    else:
        df = get_all_tables(engine)
        rows = df.to_dict("records")
        print(f"Exporting all {len(rows)} tables...")

    # ---- Export ----
    export_kwargs = dict(
        engine=engine,
        dest=output_dir,
        log_path=log_path,
        overwrite=args.overwrite,
        chunk_sz=args.chunk_size,
    )

    if len(rows) == 1:
        # Single-table path — no thread pool overhead
        result = export_table(rows[0], **export_kwargs)
        print(result)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(export_table, row, **export_kwargs): row
                for row in rows
            }
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Tables exported"
            ):
                result = future.result()
                if result and "FAILED" in result:
                    tqdm.write(f"  !! {result}")

    print(f"\nDone. Log written to: {log_path}")


if __name__ == "__main__":
    main()
