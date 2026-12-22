import logging
import re
from datetime import datetime
from functools import reduce
from typing import List, Optional, Union

import boto3
import botocore
import numpy as np
import pandas as pd
import psycopg2
import urllib3
from botocore.config import Config
from job_framework.utils import register_transformer
from psycopg2 import errors
import awswrangler as wr
import re

urllib3.PoolManager(maxsize=100)
boto3_global_config = Config(max_pool_connections=50)
s3_client_config = Config(max_pool_connections=100)

logger = logging.getLogger(__name__)

BRAND_MAPPING = {
    "GI": "Hilton Garden Inn",
    "RL": "Red Lion",
    "SH": "Scandic",
    "LX": "SLH",
    "DT": "DoubleTree by Hilton",
    "UNK": "Unknown",
    "PE": "Spark",
    "IND": "Independent",
    "EJ": "Explora Journeys",
    "SA": "Signia Hilton",
    "CI": "Conrad",
    "HH": "Hilton",
    "RU": "Tru By Hilton",
    "OU": "AutoCamp",
    "HT": "Home2 Suites by Hilton",
    "UP": "Tapestry By Hilton",
    "UC": "Tapestry Collection by Hilton",
    "EY": "LivSmart Studios by Hilton",
    "HX": "Hampton",
    "AQ": "Apartment Collection By Hilton",
    "WA": "Waldorf Astoria Hotels & Resorts",
    "QQ": "Curio Collection by Hilton",
    "ID": "Outset Collection by Hilton",
    "GV": "Hilton Grand Vacations",
    "PO": "Tempo by Hilton",
    "GU": "Graduate by Hilton",
    "ND": "NoMad",
    "PY": "Canopy",
    "ES": "Embassy",
    "OL": "LXR Hotels and Resorts",
    "YH": "YOTEL",
    "UA": "Motto",
    "MH": "Motto by Hilton",
    "HW": "Homewood by Hilton",
    "HS": "Homewood Suites by Hilton"
}

REVERSE_BRAND_MAPPING = {v.lower(): k for k, v in BRAND_MAPPING.items()}

@register_transformer
def fill_missing_brand_fields(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Fills missing brand_cd from brand_name or missing brand_name from brand_cd.
    
    Accepts **kwargs to absorb framework parameters like schema, target_table, etc.
    """
    if "brand_cd" not in df.columns:
        df["brand_cd"] = ""
    if "brand_name" not in df.columns:
        df["brand_name"] = ""

    # Normalize empty/null values
    df["brand_cd"] = df["brand_cd"].fillna("").astype(str).str.strip()
    df["brand_name"] = df["brand_name"].fillna("").astype(str).str.strip()

    # 1. Fill missing brand_name using brand_cd
    mapped_names = df["brand_cd"].map(BRAND_MAPPING)
    df["brand_name"] = df["brand_name"].mask(
        (df["brand_name"] == "") | df["brand_name"].isna(), mapped_names
    )

    # 2. Fill missing brand_cd using brand_name
    mapped_cds = df["brand_name"].str.lower().map(REVERSE_BRAND_MAPPING)
    df["brand_cd"] = df["brand_cd"].mask(
        (df["brand_cd"] == "") | df["brand_cd"].isna(), mapped_cds
    )

    # Clean up remaining nulls/NAs with defaults
    df["brand_cd"] = df["brand_cd"].fillna("")
    df["brand_name"] = df["brand_name"].fillna("")

    return df

@register_transformer
def transform_macro_exchange_rates_multi_freq(
    df: pd.DataFrame, target_frequency: str = "Monthly", **kwargs
) -> pd.DataFrame:
  """Transformer for Multi-Frequency IMF Exchange Rate CSV data:

  Filters exclusively for Australia (4), Singapore (5), Japan (6), India (7),
  South Korea (8), and Malaysia (9).
  Maps SERIES_CODE to indicator_code and unpivots time columns.
  Uses .sum() during quarter aggregation so weekly allocate_metric_value
  disaggregates cleanly back to full monthly total sum.
  """
  logger.info("=== [START] transform_macro_exchange_rates_multi_freq ===")
  raw = df.copy()

  geo_map = {
      "australia": 4,
      "aus": 4,
      "singapore": 5,
      "sgp": 5,
      "japan": 6,
      "jpn": 6,
      "india": 7,
      "ind": 7,
      "south korea": 8,
      "korea, republic of": 8,
      "republic of korea": 8,
      "korea": 8,
      "kor": 8,
      "malaysia": 9,
      "mys": 9,
  }

  raw["country_clean"] = (
      raw["COUNTRY"]
      .astype(str)
      .str.replace(r"\s*\([^)]*\)", "", regex=True)
      .str.strip()
  )
  raw["geo_key"] = raw["country_clean"].str.lower().map(geo_map)

  filtered = raw.dropna(subset=["geo_key"]).copy()
  filtered["geo_key"] = filtered["geo_key"].astype(int)

  matched_countries = filtered["country_clean"].unique().tolist()
  logger.info(
      f"[Exchange Rates Multi] Filtered dataset to {len(matched_countries)}"
      f" target countries: {matched_countries}"
  )

  if "FREQUENCY" in filtered.columns:
    freq_filtered = filtered[
        filtered["FREQUENCY"].astype(str).str.title()
        == target_frequency.title()
    ]
    if not freq_filtered.empty:
      filtered = freq_filtered

  if target_frequency.title() == "Monthly":
    time_cols = [c for c in filtered.columns if re.search(r"^\d{4}-M\d{2}$", str(c))]
  elif target_frequency.title() == "Quarterly":
    time_cols = [c for c in filtered.columns if re.search(r"^\d{4}-Q[1-4]$", str(c))]
  else:
    time_cols = [c for c in filtered.columns if re.search(r"^\d{4}$", str(c))]

  id_vars = ["SERIES_CODE", "INDICATOR", "COUNTRY", "geo_key"]
  if "SCALE" in filtered.columns:
    id_vars.append("SCALE")

  melted = filtered.melt(
      id_vars=id_vars,
      value_vars=time_cols,
      var_name="raw_time_period",
      value_name="value",
  )

  melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
  melted = melted.dropna(subset=["value"])

  if target_frequency.title() == "Monthly":
    melted["calendar_year"] = (
        melted["raw_time_period"].str.extract(r"^(\d{4})")[0].astype(int)
    )
    month_num = (
        melted["raw_time_period"].str.extract(r"-M(\d{2})")[0].astype(int)
    )
    melted["time_period"] = "Q" + (((month_num - 1) // 3) + 1).astype(str)

  elif target_frequency.title() == "Quarterly":
    melted["calendar_year"] = (
        melted["raw_time_period"].str.extract(r"^(\d{4})")[0].astype(int)
    )
    melted["time_period"] = melted["raw_time_period"].str.extract(r"-(Q[1-4])")[
        0
    ]

  else:
    melted["calendar_year"] = pd.to_numeric(
        melted["raw_time_period"], errors="coerce"
    ).astype(int)
    melted["time_period"] = "Annual"

  melted["indicator_code"] = melted["SERIES_CODE"].astype(str).str.strip()
  melted["indicator_name"] = melted["INDICATOR"].astype(str).str.strip()
  melted["units"] = "National Currency Unit per USD"
  melted["scale"] = (
      melted["SCALE"].astype(str).str.strip()
      if "SCALE" in melted.columns
      else "Units"
  )
  melted["measurement"] = "Rate"
  melted["source_details"] = "International Monetary Fund (IMF) - STA"
  melted["additional_source_details"] = "Historical Exchange Rate Data"
  melted["contact_email"] = "help@data.imf.org"

  # CRITICAL: Use .sum() so quarterly allocation sums back to full monthly total
  grouped_df = (
      melted.groupby(
          [
              "geo_key",
              "calendar_year",
              "time_period",
              "indicator_code",
              "indicator_name",
              "units",
              "scale",
              "measurement",
              "source_details",
              "additional_source_details",
              "contact_email",
          ],
          as_index=False,
      )["value"]
      .sum()
  )

  output_df = grouped_df[[
      "geo_key",
      "indicator_name",
      "indicator_code",
      "units",
      "scale",
      "measurement",
      "calendar_year",
      "time_period",
      "value",
      "source_details",
      "additional_source_details",
      "contact_email",
  ]].copy()

  logger.info(
      f"[Exchange Rates Multi] Successfully generated {len(output_df)} records."
  )
  logger.info("=== [END] transform_macro_exchange_rates_multi_freq ===")
  return output_df

@register_transformer
def transform_macro_exchange_rates_annual(
    df: pd.DataFrame, **kwargs
) -> pd.DataFrame:
  """Transformer for Annual Exchange Rates CSV data:

  Filters exclusively for Australia (4), Singapore (5), Japan (6), India (7),
  South Korea (8), and Malaysia (9).
  Aggregates data to EXACTLY 1 row per country per year so that post-processing
  allocate_metric_value step disaggregates cleanly across dim_time weeks.
  """
  logger.info("=== [START] transform_macro_exchange_rates_annual ===")
  raw = df.copy()

  # 1. Dynamically locate Economy, Indicator, and Unit columns
  economy_col = [c for c in raw.columns if "Economy" in c or "Country" in c][0]
  indicator_col = [c for c in raw.columns if "Indicator" in c][0]
  unit_col_candidates = [
      c for c in raw.columns if "Unit" in c or "Measure" in c
  ]
  unit_col = unit_col_candidates[0] if unit_col_candidates else None

  # 2. Extract and clean country names from Economy column
  raw["country_clean"] = (
      raw[economy_col]
      .astype(str)
      .str.replace(r"\s*\([^)]*\)", "", regex=True)
      .str.strip()
  )

  # 3. Exact Geo Key Mapping (Strictly for the 6 target countries)
  geo_map = {
      "australia": 4,
      "singapore": 5,
      "japan": 6,
      "india": 7,
      "korea, republic of": 8,
      "south korea": 8,
      "republic of korea": 8,
      "korea": 8,
      "malaysia": 9,
  }

  raw["geo_key"] = raw["country_clean"].str.lower().map(geo_map)
  filtered = raw.dropna(subset=["geo_key"]).copy()
  filtered["geo_key"] = filtered["geo_key"].astype(int)

  # 4. Extract year columns (2000 through 2026)
  target_years = [str(y) for y in range(2000, 2027)]
  year_cols = [c for c in filtered.columns if str(c).strip() in target_years]

  # 5. Dynamic id_vars for melting
  id_vars = [indicator_col, "country_clean", "geo_key"]
  if unit_col and unit_col in filtered.columns:
    id_vars.append(unit_col)

  # Melt yearly columns into calendar_year and value
  melted = filtered.melt(
      id_vars=id_vars,
      value_vars=year_cols,
      var_name="calendar_year",
      value_name="value",
  )

  # 6. Clean numeric values
  melted["calendar_year"] = pd.to_numeric(
      melted["calendar_year"], errors="coerce"
  ).astype("Int64")
  melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
  melted = melted.dropna(subset=["value", "calendar_year"])

  # 7. Metadata assignment
  melted["indicator_name"] = melted[indicator_col].astype(str).str.strip()
  melted["indicator_code"] = (
      melted["indicator_name"]
      .str.upper()
      .str.replace(r"[^A-Z0-9]+", "_", regex=True)
      .str.strip("_")
  )

  if unit_col and unit_col in melted.columns:
    melted["units"] = melted[unit_col].astype(str).str.strip()
    melted["units"] = melted["units"].replace(
        ["", "nan", "None"], "National Currency Unit per US Dollar"
    )
  else:
    melted["units"] = "National Currency Unit per US Dollar"

  melted["time_period"] = "Annual"

  # 8. CRITICAL: Deduplicate / Group to EXACTLY 1 row per (geo_key, calendar_year, time_period)
  # Uses mean() for exchange rate averages across duplicate header rows
  grouped_df = (
      melted.groupby(
          [
              "geo_key",
              "calendar_year",
              "time_period",
              "indicator_name",
              "indicator_code",
              "units",
          ],
          as_index=False,
      )["value"]
      .mean()
  )

  # 9. Static Schema Metadata
  grouped_df["scale"] = "Units"
  grouped_df["measurement"] = "Rate"
  grouped_df["source_details"] = (
      "International Monetary Fund / Asian Development Bank"
  )
  grouped_df["additional_source_details"] = (
      "Official Exchange Rates (local currency units per $, period averages)"
  )
  grouped_df["contact_email"] = "info@adb.org"

  output_df = grouped_df[[
      "geo_key",
      "indicator_name",
      "indicator_code",
      "units",
      "scale",
      "measurement",
      "calendar_year",
      "time_period",
      "value",
      "source_details",
      "additional_source_details",
      "contact_email",
  ]].copy()

  logger.info(
      f"[Exchange Rates] Generated {len(output_df)} annual records (1 row per"
      f" country-year)."
  )
  logger.info("=== [END] transform_macro_exchange_rates_annual ===")

  return output_df

@register_transformer
def transform_macro_japan_inbound(
    df: pd.DataFrame, indicator_code: str = "JP_INBOUND_PASSENGERS", **kwargs
) -> pd.DataFrame:
  """Transformers for Japan Inbound Monthly CSV data:

  Aggregates monthly data to Quarterly granularity (1 row per Q1-Q4) so that
  post-processing dim_time joins allocate metric values accurately without
  value loss.
  """
  logger.info("=== [START] transform_macro_japan_inbound ===")
  raw = df.copy()

  year_col = raw.columns[0]
  month_cols = [
      "Jan",
      "Feb",
      "Mar",
      "Apr",
      "May",
      "Jun",
      "Jul",
      "Aug",
      "Sep",
      "Oct",
      "Nov",
      "Dec",
  ]
  actual_month_cols = [c for c in month_cols if c in raw.columns]

  # 1. Melt monthly columns into long format
  melted = raw.melt(
      id_vars=[year_col],
      value_vars=actual_month_cols,
      var_name="month_label",
      value_name="value",
  )

  month_num_map = {
      "Jan": 1,
      "Feb": 2,
      "Mar": 3,
      "Apr": 4,
      "May": 5,
      "Jun": 6,
      "Jul": 7,
      "Aug": 8,
      "Sep": 9,
      "Oct": 10,
      "Nov": 11,
      "Dec": 12,
  }

  melted["month_num"] = melted["month_label"].map(month_num_map)
  melted["calendar_year"] = pd.to_numeric(
      melted[year_col], errors="coerce"
  ).astype("Int64")

  # 2. Clean metric values
  melted["value"] = (
      melted["value"].astype(str).str.replace(",", "", regex=False)
  )
  melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
  melted = melted.dropna(subset=["value", "calendar_year"])

  # 3. Assign Quarter string (Q1-Q4)
  melted["time_period"] = "Q" + (((melted["month_num"] - 1) // 3) + 1).astype(
      str
  )

  # 4. CRITICAL: Group by Year and Quarter to produce EXACTLY 1 row per Quarter
  quarterly_df = (
      melted.groupby(["calendar_year", "time_period"], as_index=False)["value"]
      .sum()
  )

  # 5. Populate metadata columns
  quarterly_df["indicator_name"] = "Inbound Monthly Visitors / Passengers"
  quarterly_df["indicator_code"] = indicator_code
  quarterly_df["units"] = "Persons"
  quarterly_df["scale"] = "Units"
  quarterly_df["measurement"] = "Count"
  quarterly_df["source_details"] = "Japan National Tourism Organization (JNTO)"
  quarterly_df["additional_source_details"] = "Japan Inbound Monthly Graph Data"
  quarterly_df["contact_email"] = "info@jnto.go.jp"
  quarterly_df["geo_key"] = 6  # Japan

  logger.info(
      f"[Japan Inbound] Aggregated to {len(quarterly_df)} quarterly records."
      f" Total value = {quarterly_df['value'].sum():,.2f}"
  )
  logger.info("=== [END] transform_macro_japan_inbound ===")

  return quarterly_df


@register_transformer
def transform_macro_singapore_air_passengers(
    df: pd.DataFrame, **kwargs
) -> pd.DataFrame:
  """Transformer for Singapore Monthly Air Passengers CSV data:

  Aggregates monthly data to Quarterly granularity (1 row per Q1-Q4) so that
  post-processing dim_time joins allocate metric values accurately.
  """
  logger.info("=== [START] transform_macro_singapore_air_passengers ===")
  raw = df.copy()

  target_metrics = [
      "Total Aircraft Arrivals And Departures",
      "Total Passengers",
      "Total Air Cargo Tonnage",
      "Total Mail",
  ]

  series_col = [c for c in raw.columns if "Series" in c or "Data" in c][0]
  raw = raw[raw[series_col].astype(str).str.strip().isin(target_metrics)]

  period_cols = [
      c for c in raw.columns if re.search(r"^\d{4}[A-Z][a-z]{2}$", str(c))
  ]

  melted = raw.melt(
      id_vars=[series_col],
      value_vars=period_cols,
      var_name="period_label",
      value_name="value",
  )

  melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
  melted = melted.dropna(subset=["value"])

  melted["calendar_year"] = (
      melted["period_label"].str.extract(r"(\d{4})")[0].astype(int)
  )
  month_str = melted["period_label"].str.extract(r"([A-Z][a-z]{2})")[0]

  month_num_map = {
      "Jan": 1,
      "Feb": 2,
      "Mar": 3,
      "Apr": 4,
      "May": 5,
      "Jun": 6,
      "Jul": 7,
      "Aug": 8,
      "Sep": 9,
      "Oct": 10,
      "Nov": 11,
      "Dec": 12,
  }
  melted["month_num"] = month_str.map(month_num_map)
  melted["time_period"] = "Q" + (((melted["month_num"] - 1) // 3) + 1).astype(
      str
  )

  metric_code_map = {
      "Total Aircraft Arrivals And Departures": "SG_AIRCRAFT_ARR_DEP",
      "Total Passengers": "SG_TOTAL_PASSENGERS",
      "Total Air Cargo Tonnage": "SG_AIR_CARGO_TONNAGE",
      "Total Mail": "SG_TOTAL_MAIL",
  }

  melted["indicator_name"] = melted[series_col].astype(str).str.strip()
  melted["indicator_code"] = melted["indicator_name"].map(metric_code_map)

  # Group by Year, Quarter, and Metric to get 1 record per Quarter
  quarterly_df = (
      melted.groupby(
          [
              "calendar_year",
              "time_period",
              "indicator_name",
              "indicator_code",
          ],
          as_index=False,
      )["value"]
      .sum()
  )

  # Assign static metadata fields
  quarterly_df["units"] = quarterly_df["indicator_name"].apply(
      lambda name: (
          "Tonnes"
          if "Tonnage" in name
          else (
              "Count"
              if "Mail" in name or "Passengers" in name
              else "Movements"
          )
      )
  )
  quarterly_df["scale"] = "Units"
  quarterly_df["measurement"] = "Count"
  quarterly_df["source_details"] = "Singapore Department of Statistics (DOS)"
  quarterly_df["additional_source_details"] = (
      "Singapore Monthly Air Passengers Data"
  )
  quarterly_df["contact_email"] = "info@singstat.gov.sg"
  quarterly_df["geo_key"] = 5  # Singapore

  logger.info(
      f"[Singapore Air] Aggregated to {len(quarterly_df)} quarterly records across"
      f" 4 metrics. Total sum = {quarterly_df['value'].sum():,.2f}"
  )
  logger.info("=== [END] transform_macro_singapore_air_passengers ===")
  return quarterly_df

    

@register_transformer
def replace_keys_from_dimension_apac(
    df: pd.DataFrame,
    dim_table: str,
    join_cols: list,
    dim_id_col: str,
    fact_fk_col: str = None,
    exclude_cols: list = None,
    **kwargs
) -> pd.DataFrame:
    """
    APAC-specific transformer for mapping dimension surrogate keys.
    Maps dim_id_col (e.g. indicator_key) onto fact tables while explicitly
    preserving essential fact table join keys (such as geo_key).
    """
    fact_fk_col = fact_fk_col or dim_id_col
    exclude_cols = exclude_cols or []

    # Access the dimension DataFrame from pipeline context/kwargs
    dim_dfs = kwargs.get("dim_dfs", {})
    dim_df = dim_dfs.get(dim_table)

    if dim_df is None or dim_df.empty:
        raise ValueError(f"Dimension table '{dim_table}' not found in pipeline context or is empty.")

    # Select necessary columns from the dimension table
    dim_subset_cols = list(set(join_cols + [dim_id_col]))
    dim_subset = dim_df[dim_subset_cols].drop_duplicates()

    # Perform left join to attach surrogate key
    merged = df.merge(dim_subset, on=join_cols, how="left")

    # Drop join metadata columns, but EXPLICITLY KEEP columns listed in exclude_cols (e.g., 'geo_key')
    cols_to_drop = [c for c in join_cols if c not in exclude_cols]

    if fact_fk_col != dim_id_col and fact_fk_col in merged.columns:
        cols_to_drop.append(fact_fk_col)

    merged = merged.drop(columns=[c for c in cols_to_drop if c in merged.columns])

    if dim_id_col != fact_fk_col:
        merged = merged.rename(columns={dim_id_col: fact_fk_col})

    return merged

@register_transformer
def transform_macro_multiple_sheets_v2_apac(df, **kwargs) -> pd.DataFrame:
  """APAC-specific macro economic unpivot transformer.

  Prioritizes quarterly columns (e.g. 2026Q1-Q4) over annual total columns
  (e.g. 2026) when both exist, preventing double-counting of annual totals.
  """
  logger.info("=== [START] transform_macro_multiple_sheets_v2_apac ===")
  sheet_dfs = []

  if isinstance(df, dict):
    items = df.items()
  elif isinstance(df, pd.DataFrame):
    items = [("data", df)]
  else:
    raise TypeError(f"Unsupported input type passed to transformer: {type(df)}")

  for sheet_name, raw in items:
    if not isinstance(raw, pd.DataFrame) or raw.empty:
      continue

    # Clean column names by stripping extra spaces
    raw.columns = raw.columns.astype(str).str.strip()

    # Identify quarterly columns vs annual columns
    q_cols = [c for c in raw.columns if re.search(r"^\d{4}Q[1-4]$", str(c))]
    y_cols = [c for c in raw.columns if re.search(r"^\d{4}$", str(c))]

    # Exclude annual columns for years that already have quarterly breakdowns
    if q_cols:
      years_with_quarters = set(
          [
              re.search(r"^\d{4}", c).group(0)
              for c in q_cols
              if re.search(r"^\d{4}", c)
          ]
      )
      valid_y_cols = [c for c in y_cols if str(c) not in years_with_quarters]
      period_cols = q_cols + valid_y_cols
    else:
      period_cols = y_cols

    id_vars = [
        "Location",
        "Location code",
        "Indicator",
        "Indicator code",
        "Units",
        "Scale",
        "Measurement",
        "Source details",
        "Additional source details",
        "Contact email",
        "geo_key",
    ]
    actual_id_vars = [c for c in id_vars if c in raw.columns]

    # Melt each sheet independently with deduplicated period columns
    melted = raw.melt(
        id_vars=actual_id_vars,
        value_vars=period_cols,
        var_name="period_label",
        value_name="value",
    )
    sheet_dfs.append(melted)

  if not sheet_dfs:
    return pd.DataFrame()

  fact = pd.concat(sheet_dfs, ignore_index=True)

  # Coerce 'NA' strings to NaN and drop missing values
  fact["value"] = pd.to_numeric(fact["value"], errors="coerce")
  fact = fact.dropna(subset=["value"])

  # Extract calendar_year and time_period
  fact["period_label"] = fact["period_label"].astype(str).str.strip()
  fact["calendar_year"] = (
      fact["period_label"].str.extract(r"(\d{4})")[0].astype("Int64")
  )
  fact["time_period"] = (
      fact["period_label"].str.extract(r"(Q[1-4])")[0].fillna("Annual")
  )

  # Standardize metadata column names
  rename_map = {
      "Location code": "location_code",
      "Indicator code": "indicator_code",
      "Indicator": "indicator_name",
      "Measurement": "measurement",
      "Units": "units",
      "Scale": "scale",
      "Source details": "source_details",
      "Additional source details": "additional_source_details",
      "Contact email": "contact_email",
  }
  fact = fact.rename(columns=rename_map)

  cols_to_fix = [
      "location_code",
      "indicator_code",
      "indicator_name",
      "units",
      "scale",
      "measurement",
      "source_details",
      "additional_source_details",
      "contact_email",
      "time_period",
  ]
  for col in cols_to_fix:
    if col in fact.columns:
      fact[col] = fact[col].fillna("").astype(str).str.strip()

  # Disambiguate indicator_code using measurement
  if "measurement" in fact.columns and "indicator_code" in fact.columns:

    def make_unique_code(row):
      base_code = str(row["indicator_code"]).strip()
      meas = str(row["measurement"]).strip().lower()

      if "annualised q/q" in meas or "q/q" in meas:
        return f"{base_code}_Q_Q"
      elif "change y/y" in meas or "y/y" in meas:
        return f"{base_code}_Y_Y"
      elif meas:
        clean_meas = re.sub(r"[^A-Za-z0-9]+", "_", meas).strip("_").upper()
        return f"{base_code}_{clean_meas}"
      return base_code

    fact["indicator_code"] = fact.apply(make_unique_code, axis=1)

  logger.info(
      f"[Macro Multi-Sheet] Generated {len(fact)} records. Total sum ="
      f" {fact['value'].sum():,.2f}"
  )
  logger.info("=== [END] transform_macro_multiple_sheets_v2_apac ===")

  return fact


# @register_transformer
# def transform_competitor_metrics(
#     df_list: list[pd.DataFrame],
#     geo_mapping: dict = None,
#     **kwargs
# ) -> pd.DataFrame:
#     """Standardizes STR Parquet data at the daily DATE level, running a completely
#     dynamic geographic mapping engine agnostic to any specific country.
#     """
#     print("\n========= [PHASE 1: INITIALIZATION] =========", flush=True)
    
#     final_expected_columns = [
#         "date", "geo_key", "brand_nm",
#         "hiltontyavail", "hiltontysold", "hiltontyrev",
#         "comptyavail_w", "comptysold_w", "comptyrev_w",
#         "hiltonlyavail", "hiltonlysold", "hiltonlyrev",
#         "complyavail_w", "complysold_w", "complyrev_w"
#     ]

#     if not df_list or all(df is None or df.empty for df in df_list):
#         return pd.DataFrame(columns=final_expected_columns)

#     metrics_map = final_expected_columns[3:]

#     processed = []
#     for idx, raw_df in enumerate(df_list):
#         if raw_df is None or raw_df.empty:
#             continue

#         df = raw_df.copy()
#         df.columns = [str(c).strip().lower() for c in df.columns]
#         working_df = pd.DataFrame()
        
#         working_df["brand"] = df.get("brand", df.get("brand_nm", df.get("brandname", "UNKNOWN BRAND")))
#         working_df["country"] = df.get("country", df.get("iso_country", df.get("marketcountry", df.get("country_name", ""))))
#         working_df["tydate"] = df.get("tydate", df.get("date", df.get("report_date", df.get("week_start", None))))

#         if "geo_key" in df.columns:
#             working_df["geo_key"] = df["geo_key"]
            
#         if "inncode" in df.columns or "inn_code" in df.columns:
#             working_df["inncode"] = df.get("inncode", df.get("inn_code"))
#             working_df["inncode"] = working_df["inncode"].astype(str).str.strip().str.upper()
#         else:
#             working_df["inncode"] = "ALL"

#         for metric in metrics_map:
#             working_df[metric] = df.get(metric, df.get(metric.replace("_w", ""), 0))

#         working_df["brand"] = working_df["brand"].astype(str).str.strip()
#         working_df["country"] = working_df["country"].astype(str).str.strip()
#         working_df["date"] = pd.to_datetime(working_df["tydate"], errors="coerce")
#         processed.append(working_df)

#     df = pd.concat(processed, ignore_index=True)

#     if "inncode" in df.columns and not df["inncode"].isna().all():
#         df = df.dropna(subset=["date", "inncode"])
#     else:
#         df = df.dropna(subset=["date"])
        
#     # df = df.dropna(subset=["date", "inncode"])

#     print("\n========= [PHASE 3: DYNAMIC GEOGRAPHIC MAPPING] =========", flush=True)
#     if geo_mapping:
#         df["country_clean"] = df["country"].astype(str).str.lower().str.strip()
#         df["geo_key"] = np.nan
#         for country_key, config_value in geo_mapping.items():
#             # Standardize config key lookup
#             norm_main_key = str(country_key).lower().strip()
#             if isinstance(config_value, dict):
#                 geo_id = config_value.get("id")
#                 # Normalize all lookup variations to lowercase strips
#                 aliases = [str(a).lower().strip() for a in config_value.get("aliases", [])]
#             else:
#                 geo_id = config_value
#                 aliases = []
#             search_pool = [norm_main_key] + aliases
#             unmapped_mask = df["geo_key"].isna()
            
#             if not unmapped_mask.any():
#                 break
            
#             # match_mask = df["country_clean"].isin(search_pool)
#             # df.loc[unmapped_mask & match_mask, "geo_key"] = geo_id

#             match_mask = df["country_clean"].isin(search_pool)
#             if "source_geo_key" in df.columns or "geo_key" in df.columns:
#                 source_key_col = "geo_key" if "geo_key" in df.columns else "source_geo_key"
#                 source_geo_clean = df[source_key_col].astype(str).str.split('.').str[0].str.strip()
#                 geo_id_str = str(geo_id).split('.')[0].strip()
#                 match_mask = match_mask | (source_geo_clean == geo_id_str)
#             df.loc[unmapped_mask & match_mask, "geo_key"] = geo_id

#             unmapped_mask = df["geo_key"].isna()
#             if unmapped_mask.any():
#                 for term in search_pool:
#                     sub_mask = df["country_clean"].str.contains(term, na=False, regex=False)
#                     df.loc[unmapped_mask & sub_mask, "geo_key"] = geo_id

#         df = df.dropna(subset=["geo_key"])
#     else:
#         return pd.DataFrame(columns=final_expected_columns)

#     if df.empty:
#         return pd.DataFrame(columns=final_expected_columns)

#     df = df.rename(columns={"brand": "brand_nm"})
#     df["date"] = df["date"].dt.strftime('%Y-%m-%d')

#     for col in metrics_map:
#         df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

#     print("\n========= [PHASE 4: DAILY AGGREGATION] =========", flush=True)
#     groupby_cols = ["date", "geo_key", "brand_nm"]
#     df_agg = df.groupby(groupby_cols, as_index=False).agg({col: "sum" for col in metrics_map})
    
#     return df_agg[final_expected_columns]

@register_transformer
def transform_competitor_metrics(
    df_list: list[pd.DataFrame],
    geo_mapping: dict = None,
    **kwargs
) -> pd.DataFrame:
    """Standardizes STR Parquet data at the daily DATE level, running a completely
    dynamic geographic mapping engine agnostic to any specific country.
    """
    print("\n========= [PHASE 1: INITIALIZATION] =========", flush=True)
    
    final_expected_columns = [
        "date", "geo_key", "brand_nm",
        "hiltontyavail", "hiltontysold", "hiltontyrev",
        "comptyavail_w", "comptysold_w", "comptyrev_w",
        "hiltonlyavail", "hiltonlysold", "hiltonlyrev",
        "complyavail_w", "complysold_w", "complyrev_w"
    ]

    if not df_list or all(df is None or df.empty for df in df_list):
        return pd.DataFrame(columns=final_expected_columns)

    metrics_map = final_expected_columns[3:]

    processed = []
    for idx, raw_df in enumerate(df_list):
        if raw_df is None or raw_df.empty:
            continue

        df = raw_df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        working_df = pd.DataFrame()
        
        # Fallback tracking column identifiers
        working_df["brand"] = df.get("brand", df.get("brand_nm", df.get("brandname", "UNKNOWN BRAND")))
        working_df["country"] = df.get("country", df.get("iso_country", df.get("marketcountry", df.get("country_name", ""))))
        
        # Handle custom date variations safely ('date' vs 'week_start')
        working_df["tydate"] = df.get("tydate", df.get("date", df.get("report_date", df.get("week_start", None))))
        
        # Pull down source geo_key if populated by the reader stage
        if "geo_key" in df.columns:
            working_df["geo_key"] = df["geo_key"]
            
        if "inncode" in df.columns or "inn_code" in df.columns:
            working_df["inncode"] = df.get("inncode", df.get("inn_code"))
            working_df["inncode"] = working_df["inncode"].astype(str).str.strip().str.upper()
        else:
            working_df["inncode"] = "ALL"

        for metric in metrics_map:
            working_df[metric] = df.get(metric, df.get(metric.replace("_w", ""), 0))

        working_df["brand"] = working_df["brand"].astype(str).str.strip()
        working_df["country"] = working_df["country"].astype(str).str.strip()
        working_df["date"] = pd.to_datetime(working_df["tydate"], errors="coerce")
        
        processed.append(working_df)

    df = pd.concat(processed, ignore_index=True)

    # Safe Row Drop: Evaluate based on available elements
    if "inncode" in df.columns and not df["inncode"].eq("ALL").all():
        df = df.dropna(subset=["date", "inncode"])
    else:
        df = df.dropna(subset=["date"])

    print("\n========= [PHASE 3: DYNAMIC GEOGRAPHIC MAPPING] =========", flush=True)
    if geo_mapping:
        df["country_clean"] = df["country"].astype(str).str.lower().str.strip()
        
        # === FIX HERE: Do not overwrite valid numbers loaded from your SQL file ===
        if "geo_key" not in df.columns:
            df["geo_key"] = np.nan
        else:
            # Coerce existing key to numeric format so masks work correctly
            df["geo_key"] = pd.to_numeric(df["geo_key"], errors="coerce")
            
        for country_key, config_value in geo_mapping.items():
            norm_main_key = str(country_key).lower().strip()
            if isinstance(config_value, dict):
                geo_id = config_value.get("id")
                aliases = [str(a).lower().strip() for a in config_value.get("aliases", [])]
            else:
                geo_id = config_value
                aliases = []
            search_pool = [norm_main_key] + aliases
            
            unmapped_mask = df["geo_key"].isna()
            if not unmapped_mask.any():
                break
            
            match_mask = df["country_clean"].isin(search_pool)
            
            # Map based on explicit source key matches
            source_geo_clean = df["geo_key"].astype(str).str.split('.').str[0].str.strip()
            geo_id_str = str(geo_id).split('.')[0].strip()
            match_mask = match_mask | (source_geo_clean == geo_id_str)
            
            df.loc[unmapped_mask & match_mask, "geo_key"] = geo_id

            unmapped_mask = df["geo_key"].isna()
            if unmapped_mask.any():
                for term in search_pool:
                    if term == "":
                        continue
                    sub_mask = df["country_clean"].str.contains(term, na=False, regex=False)
                    df.loc[unmapped_mask & sub_mask, "geo_key"] = geo_id

        df = df.dropna(subset=["geo_key"])
    else:
        # If no mapping was defined but geo_key exists natively, allow it to pass through
        if "geo_key" not in df.columns:
            return pd.DataFrame(columns=final_expected_columns)

    if df.empty:
        return pd.DataFrame(columns=final_expected_columns)

    df = df.rename(columns={"brand": "brand_nm"})
    df["date"] = df["date"].dt.strftime('%Y-%m-%d')

    for col in metrics_map:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    print("\n========= [PHASE 4: DAILY AGGREGATION] =========", flush=True)
    groupby_cols = ["date", "geo_key", "brand_nm"]
    df_agg = df.groupby(groupby_cols, as_index=False).agg({col: "sum" for col in metrics_map})
    
    return df_agg[final_expected_columns]

@register_transformer
def generate_dim_time_weekly_monday(df=None, schema: dict = None, start_year=2020, end_year=2040, **kwargs):
    global_start = pd.Timestamp(f"{start_year}-01-01")
    first_monday = global_start - pd.to_timedelta(global_start.weekday(), unit="D")
    
    global_end = pd.Timestamp(f"{end_year}-12-31")
    dates = pd.date_range(start=first_monday, end=global_end, freq="W-MON")
    
    all_rows = []
    for dt in dates:
        iso_yr, iso_wk, _ = dt.isocalendar()
        row = {
            "week_index": int(f"{iso_yr}{iso_wk:02d}"),
            "calendar_year": dt.year,
            "calendar_month": dt.month,
            "fiscal_year": "FH" if dt.month <= 6 else "BH",
            "date": dt,
            "time_period": f"Q{((dt.month - 1)//3) + 1}"
        }
        all_rows.append(row)
            
    return pd.DataFrame(all_rows).reset_index(drop=True)


# @register_transformer
# def generate_dim_time_weekly(df=None, schema: dict = None, start_year=2020, end_year=2040, **kwargs):
#     global_start = pd.Timestamp(f"{start_year}-01-01")
#     days_since_sunday = (global_start.weekday() + 1) % 7
#     first_sunday = global_start - pd.to_timedelta(days_since_sunday, unit="D")
#     global_end = pd.Timestamp(f"{end_year}-12-31")
#     dates = pd.date_range(start=first_sunday, end=global_end, freq="W-SUN")
#     all_rows = []
#     for dt in dates:
#         lookahead_monday = dt + pd.Timedelta(days=1)
#         iso_yr, iso_wk, _ = lookahead_monday.isocalendar()
#         row = {
#             "week_index": int(f"{iso_yr}{iso_wk:02d}"),
#             "calendar_year": dt.year,
#             "calendar_month": dt.month,
#             "fiscal_year": "FH" if dt.month <= 6 else "BH",
#             "date": dt,
#             "time_period": f"Q{((dt.month - 1)//3) + 1}"
#         }
#         all_rows.append(row)
#     return pd.DataFrame(all_rows).reset_index(drop=True)

@register_transformer
def generate_dim_time_weekly(df=None, schema: dict = None, start_year=2020, end_year=2040, **kwargs):
    global_start = pd.Timestamp(f"{start_year}-01-01")
    days_since_sunday = (global_start.weekday() + 1) % 7
    first_sunday = global_start - pd.to_timedelta(days_since_sunday, unit="D")
    global_end = pd.Timestamp(f"{end_year}-12-31")
    dates = pd.date_range(start=first_sunday, end=global_end, freq="W-SUN")
    
    all_rows = []
    for dt in dates:
        # Use Saturday week-end to match get_week_start logic
        week_end = dt + pd.Timedelta(days=6)
        iso_yr, iso_wk, _ = week_end.isocalendar()
        
        row = {
            "week_index": int(f"{iso_yr}{iso_wk:02d}"),
            "calendar_year": dt.year,
            "calendar_month": dt.month,
            "fiscal_year": "FH" if dt.month <= 6 else "BH",
            "date": dt,
            "time_period": f"Q{((dt.month - 1)//3) + 1}"
        }
        all_rows.append(row)
        
    return pd.DataFrame(all_rows).drop_duplicates(subset=["week_index"]).reset_index(drop=True)

@register_transformer
def transform_macro_multiple_sheets(
    xls: pd.ExcelFile,
    sheet_names: list,
    geo_key: int,
    schema: dict = None,
    config: dict = None
) -> pd.DataFrame:
    indicator_rename_map = {
        "Consumer price index": "CPI",
        "GDP, real, LCU": "GDP",
        "Total guests in hotels": "GUESTS",
        "Guests in hotels (domestic)": "GUESTS_DOMESTIC",
        "Guests in hotels (international)": "GUESTS_INTERNATIONAL"
    }

    measurement_map = {
        "% change y/y": "YOY",
        "Level values": "LVL",
        "% annualised q/q": "QOQ"
    }

    transformed_dfs = []
    for sheet_name in sheet_names:
        df = xls.parse(sheet_name)
        time_cols = [col for col in df.columns if re.fullmatch(r"\d{4}(Q[1-4])?", str(col))]
        if not time_cols:
            continue

        melted = df.melt(
            id_vars=[col for col in df.columns if col not in time_cols],
            value_vars=time_cols,
            var_name="Period",
            value_name="value"
        )

        melted["calendar_year"] = melted["Period"].str.extract(r"^(\d{4})")[0].astype("Int64")
        melted["time_period"] = melted["Period"].str.extract(r"(Q[1-4])")[0]
        melted["time_period"] = melted["time_period"].fillna("ANNUAL")

        melted["Indicator"] = melted["Indicator"].map(indicator_rename_map).fillna(
            melted["Indicator"].str.upper().str.replace(" ", "_")
        )

        melted["Measurement"] = melted["Measurement"].map(measurement_map).fillna(
            melted["Measurement"].str.upper().str.replace(" ", "_")
        )

        melted["metric"] = melted["Indicator"] + "_" + melted["Measurement"]

        pivoted = melted.pivot_table(
            index=["calendar_year", "time_period"],
            columns="metric",
            values="value",
            aggfunc="first"
        ).reset_index()

        pivoted["geo_key"] = geo_key
        transformed_dfs.append(pivoted)

    if not transformed_dfs:
        return pd.DataFrame()

    merged_df = reduce(
        lambda left, right: pd.merge(left, right, on=["calendar_year", "time_period", "geo_key"], how="outer"),
        transformed_dfs
    )

    fixed_cols = ["calendar_year", "time_period", "geo_key"]
    metric_cols = [col for col in merged_df.columns if col not in fixed_cols]
    return merged_df[fixed_cols + sorted(metric_cols)].reset_index(drop=True)


@register_transformer
def create_holiday_table_from_list(
    df: pd.DataFrame,
    holiday_list: list[dict],
    geo_key: int,
    impact: int = 1,
    schema: dict = None
) -> pd.DataFrame:
    """
    Ingests an explicit list of holiday dates and generates a dimension table.
    Input format: [{"date": "YYYY-MM-DD", "holiday": "Name"}, ...]
    """
    records = []

    for item in holiday_list:
        d = pd.to_datetime(item["date"])
        desc = item["holiday"]
        week_start = d - pd.Timedelta(days=d.weekday())
        iso = week_start.isocalendar()
        week_index = f"{iso.year}{str(iso.week).zfill(2)}"

        records.append({
            "date": d,
            "geo_key": geo_key,
            "week_start": week_start,
            "week_index": week_index,
            "quarter": ((d.month - 1) // 3) + 1,
            "impact": impact,
            "year": d.year,
            "month": d.month,
            "description": desc
        })

    return pd.DataFrame.from_records(records)

@register_transformer
def standardize_to_weekly_grain(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    source_granularity: str,  # 'day', 'week', 'month', 'quarter'
    upsample_method: str = 'repeat',  # 'divide' or 'repeat'
    agg_func: str = 'mean',  # Used for 'day' level downsampling
    schema: dict = None
) -> pd.DataFrame:
    """
    Standardizes raw date-value data to a Weekly (Sunday-start) grain.
    """
    if date_col not in df.columns or value_col not in df.columns:
        logger.error(f"Missing columns! Needed: {[date_col, value_col]}, Found: {df.columns.tolist()}")
        raise KeyError(f"Standardize failed: {date_col} or {value_col} not found.")

    df.columns = [c.strip() for c in df.columns]
    # 1. Standardize Input
    df = df.rename(columns={date_col: 'date', value_col: 'value'}).copy()
    df['date'] = pd.to_datetime(df['date'])
    df['value'] = pd.to_numeric(df['value'], errors='coerce')

    # Ensure sorted dates
    df = df.sort_values('date')

    # 2. Case: Data is already at Week level
    if source_granularity.lower() == 'week':
        df_weekly = df[['date', 'value']].reset_index(drop=True)

    # 3. Case A: Downsampling (Day -> Week) - MODIFIED FOR SUNDAY START
    elif source_granularity.lower() == 'day':
        df = df.set_index('date')
        
        # dt.weekday handles Mon=0, Tue=1... Sat=5, Sun=6.
        # Adding 1 and modulo 7 calculates exactly how many days to roll back to reach SUNDAY.
        days_to_subtract = (df.index.weekday + 1) % 7
        df['week_start'] = df.index - pd.to_timedelta(days_to_subtract, unit='D')

        target_week = '2026-04-26'
        is_tsa = df.get('indicator_name') == 'tsa_demand' if 'indicator_name' in df.columns else True
        
        if is_tsa:
            raw_matches = df[df['week_start'].astype(str).str.startswith(target_week)]
            
            logger.info(f"=== [STANDARDIZE AUDIT: WEEK {target_week}] ===")
            logger.info(f"Raw daily records matching Sunday-grain '{target_week}': {len(raw_matches)}")
            
            if not raw_matches.empty:
                logger.info(f"Sum of values BEFORE aggregation: {raw_matches['value'].sum()}")
                logger.info(f"Raw breakdown:\n{raw_matches[['week_start', 'value']].to_string()}")
            else:
                logger.warning(f"No daily records assigned to '{target_week}' in this batch step.")
            logger.info("=========================================================")     

        df_weekly = (
            df.groupby('week_start')['value']
              .agg(agg_func)
              .reset_index()
              .rename(columns={'week_start': 'date'})
        )

    # 4. Case B: Upsampling (Month/Quarter -> Week) - MODIFIED FOR SUNDAY START
    elif source_granularity.lower() in ('month', 'quarter', 'annual'):
        df = df.set_index('date')
        if upsample_method.lower() == 'repeat':
            # Changed 'W-MON' to 'W-SUN'
            df_weekly = df['value'].resample('D').ffill().resample('W-SUN').ffill().reset_index()
            
        elif upsample_method.lower() == 'divide':
            daily = df['value'].resample('D').ffill()
            freq_map = {'month': 'MS', 'quarter': 'QS', 'annual': 'YS'}
            group_freq = freq_map.get(source_granularity.lower(), 'MS')
            
            daily_counts = daily.groupby(pd.Grouper(freq=group_freq)).transform('count')
            daily_values = daily / daily_counts
            # Changed 'W-MON' to 'W-SUN'
            df_weekly = daily_values.resample('W-SUN').sum().reset_index()
        else:
            raise ValueError("Invalid upsample_method. Use 'repeat' or 'divide'.")
    else:
        raise ValueError("Invalid source_granularity. Use 'day', 'week', 'month', 'quarter'")

    # Final rename to ensure consistency
    return df_weekly.rename(columns={'value': 'value', 'date': 'date'})

@register_transformer
def enrich_macro_metadata(
    df: pd.DataFrame,
    geo_key: int,
    indicator_name: str,
    indicator_code: str = 'NA',
    units: str = 'NA',
    scale: str = 'NA',
    measurement: str = 'NA',
    source_details: str = 'NA',
    contact_email: str = 'NA',
    additional_source_details: str = 'NA',
    description: str = 'NA',
    schema: dict = None
) -> pd.DataFrame:
    """
    Appends fact_macro metadata and time attributes.
    Converts the week-start date into a Quarter string (Q1, Q2, etc.) for time_period.
    """
    df = df.copy()
    
    # Core Dimension Columns
    df['geo_key'] = geo_key
    df['indicator_name'] = indicator_name
    df['indicator_code'] = indicator_code
    df['units'] = units
    df['scale'] = scale
    df['measurement'] = measurement
    df['source_details'] = source_details
    df['contact_email'] = contact_email
    df['additional_source_details'] = additional_source_details
    df['description'] = description
    
    # Derived Time Attributes
    # Extract year directly from the date column
    df['calendar_year'] = df['date'].dt.year.astype("Int64")
    
    # Transform date into Quarter string (e.g., 'Q1', 'Q2')
    # .dt.quarter returns 1, 2, 3, or 4; we prefix it with 'Q'
    df['time_period'] = 'Q' + df['date'].dt.quarter.astype(str)

    return df

@register_transformer
def extract_dimgeo(df: pd.DataFrame,schema:dict, data: dict) -> pd.DataFrame:
    # e.g. dedupe customer info across all fact tables
    if not isinstance(data, dict):
        raise ValueError("Input must be a dictionary.")

    # Validate column lengths
    lengths = [len(v) for v in data.values()]
    if len(set(lengths)) > 1:
        raise ValueError("All values in the dictionary must be of the same length.")
    
    return pd.DataFrame(data)

@register_transformer
def extract_unique_dimension(df: pd.DataFrame, schema: dict, columns: list) -> pd.DataFrame:
    print(f"DEBUG: Columns received in extract_unique_dimension: {df.columns.tolist()}")
    missing = [col for col in columns if col not in df.columns]
    if missing:
        critical_cols = ['channel_key', 'geo_key', 'indicator_key', 'campaign_key']
        actual_missing_critical = [col for col in missing if col in critical_cols]
        
        if actual_missing_critical:
            raise ValueError(f"Missing CRITICAL columns in DataFrame: {actual_missing_critical}")
        else:
            print(f"WARNING: Skipping optional columns defined in config but missing in source: {missing}")
    available_cols = [col for col in columns if col in df.columns]
    return df[available_cols].drop_duplicates().reset_index(drop=True)


# @register_transformer
# def extract_dimindicator(df: pd.DataFrame,schema:dict) -> pd.DataFrame:
    
#     df = df.copy()

#     df = assign_ids(df=df,schema=schema,id_col='indicator_key',start=1)

#     # df['platform'] = df['sub_channel_name'].apply(lambda x: x.split(" ")[0] if x else x)
#     # df['description'] = ''
#     # df['kpi'] = ''
#     # df['geo_key'] = 1

#     return df

@register_transformer
def extract_dimindicator(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(by=['indicator_code']).reset_index(drop=True)
    df = assign_ids(df=df, schema=schema, id_col='indicator_key', start=1)
    logger.info("=== [DIM_INDICATOR PRODUCTION REGISTRY REPORT] ===")
    logger.info(f"Total unique indicators generated in dimension table: {len(df)}")
    return df

@register_transformer
def updated_extract_dimindicator(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """
    Extracts unique dimensions and securely assigns indicator_keys.
    
    FIX IMPLEMENTED: Prevents "Surrogate Key Drift".
    Instead of wiping and reassigning keys alphabetically from 1 every run, 
    this function first checks the existing production S3 table. It retains 
    historical keys for existing indicators, and only assigns new, incremental 
    keys to brand-new indicators.
    """
    df = df.copy()
    
    # ==========================================
    # PHASE 1: CONFIGURATION & SETUP
    # ==========================================
    
    # TODO: Replace this placeholder with the exact S3 output path from your 
    # last successful SageMaker Processing Job run. (Ensure trailing slash!)
    s3_dim_path = "s3://cde-pci-train/citizen_data/transient/advanced_analytics/MMM_ETL/Dummy_China/dim_tables/dim_indicator.parquet"

    
    existing_df = None
    
    # ==========================================
    # PHASE 2: LOAD HISTORICAL MEMORY (FROM S3)
    # ==========================================
    try:
        # We read yesterday's file to use as our "Master Dictionary" for keys.
        # Note: Change to wr.s3.read_csv if your pipeline outputs CSV instead of Parquet
        existing_df = wr.s3.read_parquet(path=s3_dim_path)
        logger.info(f"Successfully loaded {len(existing_df)} historical indicators from S3.")
    except Exception as e:
        logger.warning(f"Could not read existing dim_indicator from S3. (First run or missing path). Error: {e}")

    # ==========================================
    # PHASE 3: FALLBACK LOGIC (IF S3 IS EMPTY)
    # ==========================================
    if existing_df is None or existing_df.empty:
        logger.info("No historical data found. Initializing brand new keys starting from 1...")
        df = df.sort_values(by=['indicator_code']).reset_index(drop=True)
        df = assign_ids(df=df, schema=schema, id_col='indicator_key', start=1)
        return df

    # ==========================================
    # PHASE 4: THE FIX - MAP & RETAIN EXISTING KEYS
    # ==========================================
    
    # Create a fast lookup dictionary from the S3 data: { 'indicator_code': indicator_key }
    existing_mapping = existing_df.set_index('indicator_code')['indicator_key'].to_dict()
    
    # Find the "High-Water Mark" (the highest key currently in use in production)
    max_key = int(existing_df['indicator_key'].max())
    logger.info(f"Current maximum indicator_key in production: {max_key}")

    existing_rows = []
    new_rows = []

    # Loop through today's incoming data row by row
    for _, row in df.iterrows():
        code = row['indicator_code']
        
        if code in existing_mapping:
            # IT EXISTS: Force it to keep its historical ID to protect the downstream dashboards
            row['indicator_key'] = existing_mapping[code]
            existing_rows.append(row)
        else:
            # BRAND NEW: Set it aside so we can safely assign it a new ID
            new_rows.append(row)

    # ==========================================
    # PHASE 5: APPEND NEW KEYS 
    # ==========================================
    final_df = pd.DataFrame(existing_rows)
    
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        logger.info(f"Found {len(new_df)} brand new indicators. Assigning incremental keys...")
        
        # Sort ONLY the new indicators alphabetically so assignment order is predictable
        new_df = new_df.sort_values(by=['indicator_code']).reset_index(drop=True)
        
        # Start assigning new IDs starting exactly one number higher than the highest S3 key
        new_df = assign_ids(df=new_df, schema=schema, id_col='indicator_key', start=max_key + 1)
        
        # Combine the old retained records with the brand new records
        final_df = pd.concat([final_df, new_df], ignore_index=True)
    else:
        logger.info("No new indicators detected. All historical keys successfully preserved.")

    # ==========================================
    # PHASE 6: FINAL CLEANUP
    # ==========================================
    
    # Sort the final dataframe neatly by key before returning it to the VLOOKUP step
    final_df = final_df.sort_values(by=['indicator_key']).reset_index(drop=True)

    logger.info("=== [DIM_INDICATOR PRODUCTION REGISTRY REPORT] ===")
    logger.info(f"Total indicators in updated dimension: {len(final_df)}")
    
    return final_df

    
# @register_transformer
# def extract_dimcampaign(df: pd.DataFrame, schema:dict) -> pd.DataFrame:
#     df = df.copy().dropna(how='all')
#     df = assign_ids(df=df,schema=schema,id_col='campaign_key',start=1)
#     df['objective'] = ''
#     df['geo_key'] = 1
#     return df

_NULL_LIKE = {"", "nan", "none", "null", "(null)", "<na>", "nat", "n/a"}

def _norm_key_val(x) -> str:
    """Normalise a dimension attribute so NULL / '(null)' / '' / 'N/A' all compare equal; case is kept."""
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return "N/A"
    t = str(x).replace("\xa0", " ").replace("\u200b", "").strip()
    return "N/A" if t.lower() in _NULL_LIKE else t


def assign_ids_from_reference(
    df: pd.DataFrame,
    ref_path: str,
    id_col: str,
    match_cols: list,
    fallback_cols: list = None,
    geo_key: int = None,
) -> pd.DataFrame:
    """Re-use the surrogate keys of an existing dimension (CSV / parquet export of the Redshift table).
    - rows whose combination exists in the reference get its key (exact match on match_cols,
      then on fallback_cols if given);
    - every NEW combination gets one key: max(reference key)+1, +2, ... in order of first appearance.
    Used instead of assign_ids when a `ref_path` is passed, so keys stay stable between loads."""
    path = str(ref_path)
    ref = wr.s3.read_parquet(path=path) if path.lower().endswith(".parquet") else wr.s3.read_csv(path=path, encoding="utf-8-sig")
    if geo_key is not None and "geo_key" in ref.columns:
        ref = ref[pd.to_numeric(ref["geo_key"], errors="coerce") == geo_key]
    ref = ref.dropna(subset=[id_col])

    def tuples(frame, cols):
        return list(zip(*[frame[c].map(_norm_key_val) for c in cols]))

    exact, fall = {}, {}
    for t, k in zip(tuples(ref, match_cols), ref[id_col].astype(int)):
        exact.setdefault(t, k)
    if fallback_cols:
        for t, k in zip(tuples(ref, fallback_cols), ref[id_col].astype(int)):
            fall.setdefault(t, k)

    out = df.copy()
    t_exact = tuples(out, match_cols)
    t_fall = tuples(out, fallback_cols) if fallback_cols else [None] * len(out)
    keys = []
    for te, tf in zip(t_exact, t_fall):
        k = exact.get(te)
        if k is None and tf is not None:
            k = fall.get(tf)
        keys.append(k)

    next_key = int(ref[id_col].max()) + 1 if len(ref) else 1
    new_map = {}
    for i, k in enumerate(keys):
        if k is None:
            te = t_exact[i]
            if te not in new_map:
                new_map[te] = next_key
                next_key += 1
            keys[i] = new_map[te]
    out[id_col] = pd.array(keys, dtype="int64")
    msg = (f"assign_ids_from_reference[{id_col}]: {len(exact)} reference combos; "
           f"{len(new_map)} new combos -> keys {int(ref[id_col].max()) + 1 if len(ref) else 1}..{next_key - 1}")
    logger.info(msg)
    print(msg)
    return out


@register_transformer
def extract_dimcampaign(
    df: pd.DataFrame,
    schema: dict = None,
    id_col: str = "campaign_key",
    geo_key: int = 1,
    region_key: int = 1,
    destination_key: int = 3,
    objective: str = "N/A",
    ref_path: str = None,
) -> pd.DataFrame:
    df = df.copy().dropna(how="all")

    defaults = {
        "geo_key": geo_key,
        "region_key": region_key,
        "destination_key": destination_key,
        "objective": objective,
    }

    for col, value in defaults.items():
        if col not in df.columns or df[col].isnull().all():
            df[col] = value

    # Generate surrogate IDs
    if id_col not in df.columns or df[id_col].isnull().any():
        if ref_path:   # keep the keys already in the warehouse; only new campaigns get new keys
            df = assign_ids_from_reference(
                df, ref_path=ref_path, id_col=id_col, geo_key=geo_key,
                match_cols=["campaign_name", "campaign_type", "campaign_phase"],
            )
        else:
            df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)

    return df

@register_transformer
def extract_dimcampaign_cala(
    df: pd.DataFrame, 
    schema: dict, 
    granularity_columns: list = None
) -> pd.DataFrame:
    """
    CALA-specific campaign dimension extractor.
    Preserves exact granularity keys and handles missing column defaults.
    """
    df = df.copy().dropna(how='all')
    
    if granularity_columns and len(granularity_columns) > 0:
        # Keep only specified granularity columns if present in df
        existing_cols = [col for col in granularity_columns if col in df.columns]
        df = df[existing_cols].drop_duplicates()

    # Fill default values for campaign descriptors if missing or null
    if 'campaign_name' not in df.columns:
        df['campaign_name'] = 'Standard'
    else:
        df['campaign_name'] = df['campaign_name'].fillna('Standard').replace('', 'Standard')
    if 'campaign_type' not in df.columns:
        df['campaign_type'] = 'N/A'
    else:
        df['campaign_type'] = df['campaign_type'].fillna('N/A').replace('', 'N/A')
    if 'campaign_phase' not in df.columns:
        df['campaign_phase'] = 'N/A'
    else:
        df['campaign_phase'] = df['campaign_phase'].fillna('N/A').replace('', 'N/A')
    if 'geo_key' not in df.columns or df['geo_key'].isna().all():
        df['geo_key'] = 12 
    if 'destination_key' not in df.columns or df['destination_key'].isna().all():
        df['destination_key'] = 3  # Default CALA Destination Key
    if 'region_key' not in df.columns or df['region_key'].isna().all():
        df['region_key'] = 3   # Default CALA Region Key
    if 'brand_cd' not in df.columns:
        df['brand_cd'] = ''
    df['objective'] = 'CALA Marketing'
    df = df.drop_duplicates().reset_index(drop=True)

    df = assign_ids(df=df, schema=schema, id_col='campaign_key', start=1)

    return df

@register_transformer
def extract_dimcampaign_apac(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    # Required composite key columns
    group_cols = ['campaign_name', 'campaign_type', 'campaign_phase', 'geo_key']
    for col in group_cols:
        if col not in df.columns:
            raise KeyError(f"Missing required column '{col}' before extract_dimcampaign_apac")
    df = df[df['geo_key'] > 0].copy()
    df = df.sort_values(by=group_cols).reset_index(drop=True)
    df['campaign_key'] = df.groupby('geo_key').cumcount() + 1
    if 'objective' not in df.columns:
        df['objective'] = ''
        
    return df

@register_transformer
def assign_ids(df: pd.DataFrame,schema:dict, id_col: str = "id", start: int = 1) -> pd.DataFrame:    
    df = df.copy()
    df[id_col] = range(start, start + len(df))
    return df

# @register_transformer
# def replace_keys_from_dimension(df: pd.DataFrame, dim_dfs: dict, dim_table: str, join_cols: list, dim_id_col: str, fact_fk_col: str, schema: dict, exclude_cols = []) -> pd.DataFrame:
#     if dim_table not in dim_dfs:
#         raise ValueError(f"Dimension table '{dim_table}' not found in loaded dimensions.")

#     dim_df = dim_dfs[dim_table].copy()
#     df = df.copy()

#     for col in join_cols:
#         if col in df.columns:
#             if isinstance(df[col], pd.DataFrame):
#                 logger.warning(f"Duplicate column {col} found in fact. Using first instance.")
#                 df[col] = df[col].iloc[:, 0]
#             df[col] = df[col].astype(str).str.strip()

#         if col in dim_df.columns:
#             if isinstance(dim_df[col], pd.DataFrame):
#                 dim_df[col] = dim_df[col].iloc[:, 0]
#             dim_df[col] = dim_df[col].astype(str).str.strip()
#     merged_df = df.merge(
#         dim_df[list(set(join_cols + [dim_id_col]))].drop_duplicates(),
#         on=join_cols,
#         how="left"
#     )
#     merged_df[fact_fk_col] = merged_df[dim_id_col]
#     drop_targets = [c for c in join_cols if c in merged_df.columns and c != fact_fk_col]
#     return merged_df.drop(columns=[c for c in join_cols if c in merged_df.columns and c != fact_fk_col], errors='ignore')

@register_transformer
def replace_keys_from_dimension(
    df: pd.DataFrame, 
    dim_dfs: dict, 
    dim_table: str, 
    join_cols: list, 
    dim_id_col: str, 
    fact_fk_col: str, 
    schema: dict, 
    exclude_cols=[]
) -> pd.DataFrame:
    if dim_table not in dim_dfs:
        raise ValueError(f"Dimension table '{dim_table}' not found in loaded dimensions.")

    dim_df = dim_dfs[dim_table].copy()
    df = df.copy()
    for col in join_cols:
        if col in df.columns:
            if col == 'geo_key':
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(-1).astype(int)
            else:
                df[col] = df[col].astype(str).str.strip().str.upper()

        if col in dim_df.columns:
            if col == 'geo_key':
                dim_df[col] = pd.to_numeric(dim_df[col], errors='coerce').fillna(-1).astype(int)
            else:
                dim_df[col] = dim_df[col].astype(str).str.strip().str.upper()
    lookup_df = dim_df[list(set(join_cols + [dim_id_col]))].drop_duplicates(subset=join_cols)
    merged_df = df.merge(lookup_df, on=join_cols, how="left")
    merged_df[fact_fk_col] = merged_df[dim_id_col]
    all_drop_targets = list(set(join_cols + exclude_cols))
    final_drops = [c for c in all_drop_targets if c in merged_df.columns and c != fact_fk_col]
    return merged_df.drop(columns=final_drops, errors='ignore').reset_index(drop=True)

@register_transformer
def filter_by_current_date(df, **kwargs):
    """
    Dynamically filters out future-dated rows.
    """
    date_col = kwargs.get('date_col', 'date')
    offset_days = kwargs.get('offset_days', 0)
    reason = kwargs.get('reason', 'Removing future data')
    
    df[date_col] = pd.to_datetime(df[date_col])
    # Use pd.Timestamp.now() or datetime.now()
    cutoff = pd.Timestamp(datetime.now().date()) + pd.Timedelta(days=offset_days)
    
    initial_rows = len(df)
    df = df[df[date_col] <= cutoff]
    dropped_rows = initial_rows - len(df)
    
    logger.info(f"[{reason}] Cutoff: {cutoff.date()}. Dropped {dropped_rows} rows.")
    return df

@register_transformer
def add_constant_column(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    Dynamically adds constant columns to the dataframe based on YAML args.
    
    Args:
        df (pd.DataFrame): The incoming dataframe.
        **kwargs: Key-value pairs from the YAML (e.g., description: "N/A").
        
    Returns:
        pd.DataFrame: Dataframe with the new columns added.
    """
    df_copy = df.copy()
    
    for column_name, constant_value in kwargs.items():
        df_copy[column_name] = constant_value  
    return df_copy

@register_transformer
def drop_incomplete_rows(df, columns=['week_index', 'week_start'], **kwargs):
    """Drops rows where essential dimension columns are missing."""
    before = len(df)
    df = df.dropna(subset=columns)
    after = len(df)
    print(f"DEBUG: Dropped {before - after} rows with nulls. Remaining: {after}")
    return df
    
@register_transformer
def debug_print_stats(df, label="DEBUG", **kwargs):
    print(f"\n{'='*20} {label} {'='*20}")
    total_rows = len(df)
    print(f"Total Rows in DataFrame: {total_rows}")
    print("\nNon-Null Counts (Check for mismatches):")
    print(df.count())
    print("\nNull Counts per Column:")
    nulls = df.isnull().sum()
    print(nulls[nulls > 0] if nulls.sum() > 0 else "No Nulls Found!")
    print(f"{'='*40}\n")
    return df


@register_transformer
def filter_existing_indicators_s3(df: pd.DataFrame, lookup_columns: list, path: str, cls=None, schema: dict = None, **kwargs) -> pd.DataFrame:
    if df.empty: 
        return df

    df_temp = df.copy()
    for col in lookup_columns:
        df_temp[col] = df_temp[col].fillna('N/A').astype(str).str.strip()

    try: 
        try:
            existing_df = pd.read_csv(path, encoding='utf-8')
        except UnicodeDecodeError:
            existing_df = pd.read_csv(path, encoding='cp1252')
            logger.info(f"Read {path} using cp1252 encoding.")
        for col in lookup_columns:
            if col in existing_df.columns:
                existing_df[col] = existing_df[col].fillna('N/A').astype(str).str.strip()
        merged = df_temp.merge(
            existing_df[lookup_columns].drop_duplicates(), 
            on=lookup_columns, 
            how='left', 
            indicator=True
        )
        
        filtered_indices = merged[merged['_merge'] == 'left_only'].index
        return df.loc[filtered_indices]

    except FileNotFoundError:
        logger.info(f"S3 file {path} not found. All records treated as new.")
        return df
    except Exception as e:
        logger.error(f"Unexpected error in S3 dedupe: {e}")
        return df

@register_transformer
def extract_dim_time_v2(df, id_col="week_index", table_exists=False, **kwargs):
    if df is None or df.empty:
        return df
    df = df.copy()
    if 'week_start' in df.columns:
        base_date = pd.to_datetime(df['week_start'])
        df['date'] = base_date.dt.date
        df['calendar_year'] = base_date.dt.year.astype('Int64')
        df['calendar_month'] = base_date.dt.month.astype(str)
        df['fiscal_year'] = base_date.dt.year.astype(str)
        df['time_period'] = base_date.dt.year.astype(str) + "-Q" + base_date.dt.quarter.astype(str)
    df.columns = [c.lower().strip() for c in df.columns]
    if id_col.lower() in df.columns:
        df[id_col.lower()] = pd.to_numeric(df[id_col.lower()], errors='coerce').astype('Int64')
    if not table_exists:
        df = df.drop_duplicates(subset=[id_col.lower()])
    final_cols = ['week_index', 'calendar_year', 'calendar_month', 'fiscal_year', 'date', 'time_period']
    existing_cols = [c for c in final_cols if c in df.columns]
    return df[existing_cols]
    
@register_transformer
def update_master_dim_s3(df: pd.DataFrame, path: str, lookup_columns: list, schema: dict = None, **kwargs) -> pd.DataFrame:
    if df.empty: 
        logger.warning(f"Transformer received an empty DataFrame for path: {path}")
        return df
    try:
        try:
            existing_df = pd.read_csv(path, encoding='utf-8')
            logger.info(f"Successfully read S3 file. Shape: {existing_df.shape}")
            logger.info("--- S3 File Column Datatypes ---")
            logger.info(existing_df.dtypes.to_string())            
        except (FileNotFoundError, UnicodeDecodeError, Exception) as e:
            logger.warning(f"Could not read master file (might not exist): {e}")
            existing_df = pd.DataFrame()
        logger.info(f"Incoming DataFrame shape: {df.shape}")
        master_df = pd.concat([existing_df, df], ignore_index=True)
        pre_drop_count = len(master_df)
        master_df = master_df.drop_duplicates(subset=lookup_columns)
        post_drop_count = len(master_df)
        logger.info(f"Rows before dedupe: {pre_drop_count} | After: {post_drop_count}")
        if master_df.empty:
            logger.error("Deduplication resulted in 0 rows. Check if lookup_columns are unique.")
        master_df.to_csv(path, index=False, encoding='utf-8-sig') 
        logger.info(f"Updated S3 master list at {path}")
    except Exception as e:
        logger.error(f"Failed to update S3 master: {e}")
        raise e
    return df

@register_transformer
def replace_keys_from_s3(
    df: pd.DataFrame,
    path: str,
    join_cols: list,
    dim_id_col: str,
    fact_fk_col: str,
    schema: dict = None,
    **kwargs
) -> pd.DataFrame:
    if df.empty:
        return df
    try:
        try:
            dim_df = pd.read_csv(path, encoding='utf-8')
        except UnicodeDecodeError:
            dim_df = pd.read_csv(path, encoding='cp1252')
        logger.info(f"Loaded dimension lookup from {path} for key replacement.")
        for col in join_cols:
            df[col] = df[col].astype(str).str.strip()
            dim_df[col] = dim_df[col].astype(str).str.strip()
        lookup_df = dim_df[list(set(join_cols + [dim_id_col]))].drop_duplicates()       
        merged_df = df.merge(lookup_df, on=join_cols, how="left")
        merged_df[fact_fk_col] = merged_df[dim_id_col]
        if dim_id_col != fact_fk_col:
            merged_df = merged_df.drop(columns=[dim_id_col])
        null_count = merged_df[fact_fk_col].isnull().sum()
        if null_count > 0:
            logger.warning(f"S3 KEY REPLACE: {null_count} rows failed to find a key in {path}")
        return merged_df

    except Exception as e:
        logger.error(f"Failed to replace keys from S3: {e}")
        raise e

@register_transformer
def extract_dimtime(df: pd.DataFrame, schema: dict, weekindex_col = 'week_index') -> pd.DataFrame:
    # e.g. dedupe customer info across all fact tables
    df = df.copy()

    if weekindex_col not in df.columns:
        raise ValueError(f"{weekindex_col} not found in DataFrame")    
    
    df['week_index'] = df['week_index'].apply(lambda x: int(x) if isinstance(x,str) else x)

    # Extract week number
    df['_week_str'] = df[weekindex_col].astype(str).str[-2:].str.zfill(2)
    df['_week_num'] = df['_week_str'].astype(int)
    df['fiscal_year'] = df['_week_num'].apply(lambda x: 'FH' if x <= 26 else 'BH')
    df['date'] = pd.to_datetime(df['week_start'], errors='coerce')
    df['time_period'] = 'Q' + df['date'].dt.quarter.astype(str)
    df["calendar_year"] = df["calendar_year"].astype('int64')
    df["calendar_month"] = df["calendar_month"].astype('int64')
    
    # Clean up temporary columns
    return df.drop(columns=['_week_str', '_week_num','week_start']).drop_duplicates().reset_index(drop=True)

@register_transformer
def transform_macro_multiple_sheets_v2(
    xls: pd.ExcelFile,
    sheet_names: list,
    geo_key: int,
    **kwargs
) -> pd.DataFrame:    
    sheet_dfs = []
    for sheet in sheet_names:
        df = xls.parse(sheet)
        sheet_dfs.append(df)

    raw = pd.concat(sheet_dfs, ignore_index=True)
    
    # Identify time columns (e.g., 2022, 2022Q1)
    period_cols = [c for c in raw.columns if re.search(r"\d{4}", str(c))]
    
    id_vars = [
        "Location", "Location code", "Indicator", "Indicator code",
        "Units", "Scale", "Measurement", "Source details",
        "Additional source details", "Contact email"
    ]
    actual_id_vars = [c for c in id_vars if c in raw.columns]
    
    fact = raw.melt(
        id_vars=actual_id_vars,
        value_vars=period_cols,
        var_name="period_label",
        value_name="value"
    )

    fact["value"] = pd.to_numeric(fact["value"], errors='coerce')
    
    fact = fact.dropna(subset=["value"])

    fact["period_label"] = fact["period_label"].astype(str).str.strip()    
    fact["calendar_year"] = fact["period_label"].str.extract(r"(\d{4})")[0].astype("Int64")
    fact["time_period"] = fact["period_label"].str.extract(r"(Q[1-4])")[0].fillna("ANNUAL")
    fact["geo_key"] = geo_key

    rename_map = {
        "Location code": "location_code",
        "Indicator code": "indicator_code",
        "Indicator": "indicator_name",
        "Measurement": "measurement",
        "Units": "units",
        "Scale": "scale",
        "Source details": "source_details",
        "Additional source details": "additional_source_details",
        "Contact email": "contact_email"
    }
    fact = fact.rename(columns=rename_map)
    
    # Metadata string cleanup (prevents the previous crash)
    cols_to_fix = [
        'location_code', 'indicator_code', 'indicator_name', 'units', 
        'scale', 'measurement', 'source_details', 'additional_source_details', 
        'contact_email', 'time_period'
    ]
    for col in cols_to_fix:
        if col in fact.columns:
            fact[col] = fact[col].fillna('').astype(str).str.strip()

    return fact


@register_transformer
def create_holiday_table_from_list(
    df: pd.DataFrame,
    holiday_list: list[dict],
    geo_key: int,
    impact: int = 1,
    schema: dict = None
) -> pd.DataFrame:
    """
    Ingests an explicit list of holiday dates and generates a dimension table.
    Input format: [{"date": "YYYY-MM-DD", "holiday": "Name"}, ...]
    """
    records = []

    for item in holiday_list:
        # Convert string date to pandas timestamp
        d = pd.to_datetime(item["date"])
        desc = item["holiday"]

        # Compute Monday of that date's ISO week
        week_start = d - pd.Timedelta(days=d.weekday())
        iso = week_start.isocalendar()

        # Format week_index as YYYYWW
        week_index = f"{iso.year}{str(iso.week).zfill(2)}"

        records.append({
            "date": d,
            "geo_key": geo_key,
            "week_start": week_start,
            "week_index": week_index,
            "quarter": ((d.month - 1) // 3) + 1,
            "impact": impact,
            "year": d.year,
            "month": d.month,
            "description": desc
        })

    return pd.DataFrame.from_records(records)

@register_transformer
def create_holiday_table_from_defs(
    df: pd.DataFrame,
    years: list[int],
    geo_key: int,
    holidays: list[dict],
    schema:dict
) -> pd.DataFrame:
    """
    Generates a holiday table for the given years and holiday definitions.
    Each holiday definition must include:
      - month     : int (1–12)
      - start_day : int
      - end_day   : int
      - desc      : str

    For each date in each holiday range and each year, this function computes:
      - date       : the holiday date (pd.Timestamp)
      - geo_key    : as provided
      - week_start : Monday of that holiday's ISO week
      - weekindex  : ISO year + zero-padded week number (e.g. "202301")
      - quarter    : quarter derived from week_start (1–4)
      - impact     : always 1
      - year       : calendar year of the holiday
      - month      : month of the holiday
      - desc       : description from the definition
    """
    records = []

    for year in years:
        for h in holidays:
            m = h["month"]
            sd = h["start_day"]
            ed = h["end_day"]
            desc = h["desc"]
            impact = h["impact"]

            for day in range(sd, ed + 1):
                try:
                    d = pd.Timestamp(year, m, day)
                except ValueError:
                    # Skip invalid dates (e.g., Feb 30)
                    continue

                # Compute Monday of that date's ISO week
                week_start = d - pd.Timedelta(days=d.weekday())
                iso = week_start.isocalendar()
                wk_year = iso.year
                wk_num = iso.week
                weekindex = f"{wk_year}{str(wk_num).zfill(2)}"
                quarter = ((week_start.month - 1) // 3) + 1

                records.append({
                    "date": d,
                    "geo_key": geo_key,
                    "week_start": week_start,
                    "week_index": weekindex,
                    "quarter": quarter,
                    "impact": impact,
                    "year": year,
                    "month": m,
                    "description": desc
                })

    return pd.DataFrame.from_records(records)

@register_transformer
def create_holiday_table_from_defs_multile_geo_keys(
    df: pd.DataFrame = None,
    years: list[int] = None,
    geo_key: Union[int, list[int]] = None,
    holidays: list[dict] = None,
    schema: dict = None,
    **kwargs
) -> pd.DataFrame:
    """
    Generates a holiday table supporting both global and geo-specific holiday definitions.
    """
    if not years or not holidays or geo_key is None:
        return pd.DataFrame()

    geo_keys = [geo_key] if isinstance(geo_key, int) else geo_key
    records = []

    for g_key in geo_keys:
        for yr in years:
            for h in holidays:
                # 💡 Check geo_key restriction on individual holiday
                h_geo = h.get("geo_key")
                if h_geo is not None:
                    allowed_geos = [h_geo] if isinstance(h_geo, int) else h_geo
                    if g_key not in allowed_geos:
                        continue

                # Check year restriction on individual holiday
                h_year = h.get("years")
                if h_year is not None:
                    allowed_years = [h_year] if isinstance(h_year, int) else h_year
                    if yr not in allowed_years:
                        continue

                m = h["month"]
                sd = h["start_day"]
                ed = h["end_day"]
                desc = h.get("desc", h.get("description", ""))
                impact = h.get("impact", 1)

                for day in range(sd, ed + 1):
                    try:
                        d = pd.Timestamp(yr, m, day)
                    except ValueError:
                        continue

                    week_start = d - pd.Timedelta(days=d.weekday())
                    iso = week_start.isocalendar()
                    wk_year = iso.year
                    wk_num = iso.week
                    weekindex = f"{wk_year}{str(wk_num).zfill(2)}"
                    quarter = ((week_start.month - 1) // 3) + 1

                    records.append({
                        "date": d,
                        "geo_key": g_key,
                        "week_start": week_start,
                        "week_index": weekindex,
                        "quarter": quarter,
                        "impact": impact,
                        "year": yr,
                        "month": m,
                        "description": desc
                    })

    return pd.DataFrame.from_records(records)



@register_transformer
def create_holiday_table_from_defs_multile_geo_keys_updated(
    df: pd.DataFrame = None,
    years: list[int] = None,
    geo_key: Union[int, list[int]] = None,
    holidays: list[dict] = None,
    schema: dict = None,
    append: bool = True,
    **kwargs
) -> pd.DataFrame:
    """
    Generates a holiday table supporting both global and geo-specific holiday definitions.
    If df is passed and append=True, concatenates the generated records onto the incoming DataFrame.
    """
    if not years or not holidays or geo_key is None:
        return df if df is not None else pd.DataFrame()

    geo_keys = [geo_key] if isinstance(geo_key, int) else geo_key
    records = []

    for g_key in geo_keys:
        for yr in years:
            for h in holidays:
                # Check geo_key restriction on individual holiday
                h_geo = h.get("geo_key")
                if h_geo is not None:
                    allowed_geos = [h_geo] if isinstance(h_geo, int) else h_geo
                    if g_key not in allowed_geos:
                        continue

                # Check year restriction on individual holiday
                h_year = h.get("years")
                if h_year is not None:
                    allowed_years = [h_year] if isinstance(h_year, int) else h_year
                    if yr not in allowed_years:
                        continue

                m = h["month"]
                sd = h["start_day"]
                ed = h["end_day"]
                desc = h.get("desc", h.get("description", ""))
                impact = h.get("impact", 1)

                for day in range(sd, ed + 1):
                    try:
                        d = pd.Timestamp(yr, m, day)
                    except ValueError:
                        continue

                    week_start = d - pd.Timedelta(days=d.weekday())
                    iso = week_start.isocalendar()
                    wk_year = iso.year
                    wk_num = iso.week
                    weekindex = f"{wk_year}{str(wk_num).zfill(2)}"
                    quarter = ((week_start.month - 1) // 3) + 1

                    records.append({
                        "date": d,
                        "geo_key": g_key,
                        "week_start": week_start,
                        "week_index": weekindex,
                        "quarter": quarter,
                        "impact": impact,
                        "year": yr,
                        "month": m,
                        "description": desc
                    })

    generated_df = pd.DataFrame.from_records(records)

    # Concatenate with incoming DataFrame if present and append=True
    if df is not None and not df.empty and append:
        return pd.concat([df, generated_df], ignore_index=True)

    return generated_df

@register_transformer
def extract_dimchannel(df: pd.DataFrame, schema: dict = None, id_col: str = "channel_key", geo_key: int = 2) -> pd.DataFrame:
    df = df.copy().dropna(how='all')
    if id_col not in df.columns:
        df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)
    if 'sub_channel_name' in df.columns:
        df['platform'] = df['sub_channel_name'].apply(lambda x: str(x).split(" ")[0] if pd.notnull(x) else "")
    else:
        df['platform'] = ''
    df['geo_key'] = geo_key
    df['description'] = ''
    df['kpi'] = ''   
    return df

# @register_transformer
# def extract_dimchannel_v2(df: pd.DataFrame, schema: dict = None, id_col: str = "channel_key", geo_key: int = 2) -> pd.DataFrame:
#     df = df.copy().dropna(how='all')
#     if id_col not in df.columns:
#         df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)
#     else:
#         if df[id_col].isnull().any():
#             df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)

#     if 'sub_channel_name' in df.columns:
#         df['platform'] = df['sub_channel_name'].apply(
#             lambda x: str(x).split(" ")[0] if pd.notnull(x) and str(x).strip() not in ["", "None", "nan"] else None
#         )
#         df['sub_channel_name'] = df['sub_channel_name'].fillna(df['platform'])
#     else:
#         df['platform'] = 'OTA'
#         df['sub_channel_name'] = 'Not Applicable'
        
#     df['geo_key'] = geo_key
#     df['description'] = ''
#     df['kpi'] = ''   
#     return df

@register_transformer
def extract_dimchannel_v2(
    df: pd.DataFrame,
    schema: dict = None,
    id_col: str = "channel_key",
    geo_key: int = 1,
    region_key: int = 1,
    region_name: str = "China",
    destination_key: int = 3,
    destination_name: str = "Global",
    brand_cd: str = "GEB",
    brand_name: str = "Global Enterprise Brand",
    ref_path: str = None,
) -> pd.DataFrame:
    df = df.copy().dropna(how="all")

    if "sub_channel_name" in df.columns:
        df["platform"] = df["sub_channel_name"].apply(
            lambda x: (
                str(x).split(" ")[0]
                if pd.notnull(x) and str(x).strip() not in ["", "None", "nan"]
                else None
            )
        )
        df["sub_channel_name"] = df["sub_channel_name"].fillna(df["platform"])
    else:
        df["platform"] = "OTA"
        df["sub_channel_name"] = "Not Applicable"

    defaults = {
        "geo_key": geo_key,
        "region_key": region_key,
        "region_name": region_name,
        "destination_key": destination_key,
        "destination_name": destination_name,
        "brand_cd": brand_cd,
        "brand_name": brand_name,
        "description": "",
        "kpi": "",
    }

    for col, value in defaults.items():
        if col not in df.columns:
            df[col] = value

    if id_col not in df.columns or df[id_col].isnull().any():
        if ref_path:   # keep the keys already in the warehouse; only new channels get new keys
            df = assign_ids_from_reference(
                df, ref_path=ref_path, id_col=id_col, geo_key=geo_key,
                match_cols=["channel_name", "sub_channel_name", "channel_type", "funnel_type"],
                fallback_cols=["channel_name", "sub_channel_name", "funnel_type"],
            )
        else:
            df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)

    return df

# @register_transformer
# def apac_extract_dimchannel_v2(
#     df: pd.DataFrame, 
#     schema: dict = None, 
#     id_col: str = "channel_key", 
#     geo_key: int = None,
#     **kwargs
# ) -> pd.DataFrame:
#     df = df.copy().dropna(how='all')    
#     if id_col not in df.columns or df[id_col].isnull().any():
#         df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)

#     if 'sub_channel_name' in df.columns:
#         df['platform'] = df['sub_channel_name'].apply(
#             lambda x: str(x).split(" ")[0] if pd.notnull(x) and str(x).strip() not in ["", "None", "nan"] else None
#         )
#         df['sub_channel_name'] = df['sub_channel_name'].fillna(df['platform'])
#     else:
#         df['platform'] = 'OTA'
#         df['sub_channel_name'] = 'Not Applicable'

#     if geo_key is not None and 'geo_key' not in df.columns:
#         df['geo_key'] = geo_key

#     df['description'] = ''
#     df['kpi'] = ''   
#     return df

@register_transformer
def apac_extract_dimchannel_v2(
    df: pd.DataFrame, 
    schema: dict = None, 
    id_col: str = "channel_key", 
    geo_key: int = None,
    **kwargs
) -> pd.DataFrame:
    df = df.copy().dropna(how='all')    

    # 1. Clean sub_channel_name and derive platform
    if 'sub_channel_name' in df.columns:
        df['platform'] = df['sub_channel_name'].apply(
            lambda x: str(x).split(" ")[0] if pd.notnull(x) and str(x).strip() not in ["", "None", "nan"] else None
        )
        df['sub_channel_name'] = df['sub_channel_name'].fillna(df['platform'])
    else:
        df['platform'] = 'OTA'
        df['sub_channel_name'] = 'Not Applicable'

    # 2. Add geo_key if passed explicitly
    if geo_key is not None and 'geo_key' not in df.columns:
        df['geo_key'] = geo_key

    # 3. Assign sequential channel_key PER GEO_KEY (1, 2, 3... with NO GAPS)
    if 'geo_key' in df.columns:
        # Sort so key assignment is deterministic and consistent
        sort_cols = [c for c in ['geo_key', 'channel_name', 'sub_channel_name'] if c in df.columns]
        df = df.sort_values(by=sort_cols).reset_index(drop=True)
        
        # cumcount() + 1 creates 1, 2, 3... sequentially within each geo_key partition
        df[id_col] = df.groupby('geo_key').cumcount() + 1
    else:
        df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)

    df['description'] = ''
    df['kpi'] = ''   
    return df

@register_transformer
def updated_extract_dimchannel_v2(
    df: pd.DataFrame,
    schema: dict = None,
    id_col: str = "channel_key",
    geo_key: int = 2,
) -> pd.DataFrame:
    """Extracts unique channels and securely assigns channel_keys.

    FIX IMPLEMENTED: Prevents "Surrogate Key Drift".
    Instead of wiping and reassigning keys
    this function first checks the existing production S3 table. It retains
    historical keys for existing channel configurations, and only assigns new,
    incremental keys to brand-new channels.
    """
    df = df.copy().dropna(how="all")

    # ==========================================
    # PHASE 1: CONFIGURATION & SETUP
    # ==========================================
    s3_dim_path = 's3://cde-pci-train/citizen_data/transient/advanced_analytics/MMM_ETL/Dummy_China/dim_tables/dim_channel.parquet'
    existing_df = None
    match_cols = ["channel_name", "sub_channel_name", "channel_type", "funnel_type"]

    # ==========================================
    # PHASE 2: LOAD HISTORICAL MEMORY (FROM S3)
    # ==========================================
    try:
        existing_df = wr.s3.read_parquet(path=s3_dim_path)
        logger.info(
            f"Successfully loaded {len(existing_df)} historical channels from S3."
        )
    except Exception as e:
        logger.warning(
            f"Could not read existing dim_channel from S3. (First run or missing path). Error: {e}"
        )

    # ==========================================
    # PHASE 3 & 4: KEY ASSIGNMENT ROUTING
    # ==========================================
    if existing_df is None or existing_df.empty:
        # PATH A: S3 IS EMPTY (Fallback)
        logger.info(
            "No historical data found. Initializing brand new keys starting from 1..."
        )

        if id_col not in df.columns:
            df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)
        else:
            if df[id_col].isnull().any():
                df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)
        
        final_df = df

    else:
        # PATH B: S3 EXISTS (Retain & Increment)
        existing_mapping = (
            existing_df.drop_duplicates(subset=match_cols)
            .set_index(match_cols)[id_col]
            .to_dict()
        )

        max_key = int(existing_df[id_col].max())
        logger.info(f"Current maximum channel_key in production: {max_key}")

        existing_rows = []
        new_rows = []

        for _, row in df.iterrows():
            # Build tuple safely handling missing columns if they don't exist
            channel_tuple = (
                row.get("channel_name"),
                row.get("sub_channel_name"),
                row.get("channel_type"),
                row.get("funnel_type"),
            )

            if channel_tuple in existing_mapping:
                row[id_col] = existing_mapping[channel_tuple]
                existing_rows.append(row)
            else:
                new_rows.append(row)

        final_df = pd.DataFrame(existing_rows)

        if new_rows:
            new_df = pd.DataFrame(new_rows)
            logger.info(
                f"Found {len(new_df)} brand new channels. Assigning incremental keys..."
            )
            
            # (Sorting removed here to match legacy functionality perfectly)
            new_df = assign_ids(
                df=new_df, schema=schema, id_col=id_col, start=max_key + 1
            )
            final_df = pd.concat([final_df, new_df], ignore_index=True)
        else:
            logger.info(
                "No new channels detected. All historical keys successfully preserved."
            )

    # ==========================================
    # PHASE 5: DERIVATIONS & FINAL CLEANUP
    # ==========================================
    # (This runs once for BOTH Path A and Path B)
    
    if "sub_channel_name" in final_df.columns:
        final_df["platform"] = final_df["sub_channel_name"].apply(
            lambda x: (
                str(x).split(" ")[0]
                if pd.notnull(x) and str(x).strip() not in ["", "None", "nan"]
                else None
            )
        )
        final_df["sub_channel_name"] = final_df["sub_channel_name"].fillna(
            final_df["platform"]
        )
    else:
        final_df["platform"] = "OTA"
        final_df["sub_channel_name"] = "Not Applicable"

    final_df["geo_key"] = geo_key
    final_df["description"] = ""
    final_df["kpi"] = ""

    final_df = final_df.sort_values(by=[id_col]).reset_index(drop=True)

    logger.info("=== [DIM_CHANNEL PRODUCTION REGISTRY REPORT] ===")
    logger.info(f"Total channels in updated dimension: {len(final_df)}")

    return final_df

@register_transformer
def extract_dimchannel_cala(
    df: pd.DataFrame, 
    schema: dict = None, 
    id_col: str = "channel_key", 
    granularity_columns: list = None,
    **kwargs
) -> pd.DataFrame:
    """
    CALA-specific dimension extractor for dim_channel.
    Handles dynamic column arguments and prepares dim_channel metadata.
    """
    df = df.copy().dropna(how='all')

    # Handle platform and sub_channel logic
    if 'sub_channel_name' in df.columns:
        df['platform'] = df['sub_channel_name'].apply(
            lambda x: str(x).split(" ")[0] if pd.notnull(x) and str(x).strip() not in ["", "None", "nan"] else None
        )
        df['sub_channel_name'] = df['sub_channel_name'].fillna(df['platform'])
    else:
        df['platform'] = 'OTA'
        df['sub_channel_name'] = 'Not Applicable'

    # Ensure required dimension attributes exist
    if 'description' not in df.columns:
        df['description'] = ''
    if 'kpi' not in df.columns:
        df['kpi'] = ''

    # Generate primary keys if missing or incomplete
    if id_col not in df.columns or df[id_col].isnull().any():
        df = assign_ids(df=df, schema=schema, id_col=id_col, start=1)

    return df

@register_transformer
def extract_dimindicator_v2(
    df: pd.DataFrame, 
    schema: dict, 
    id_col: str, 
    target_table: str = None, 
    table_exists: bool = False, 
    cls=None
) -> pd.DataFrame:
    """
    Assigns IDs to dim_indicator.
    If table_exists=True, it syncs with Redshift.
    If table_exists=False, it starts from 1.
    """
    df = df.copy()
    start_id = 1

    # Logic: Only attempt DB connection if flag is True
    if table_exists and target_table:
        start_id = assign_next_ids(
            target_table=target_table,
            key_column=id_col,
            cls=cls
        )
    logger.info(f"Starting from ID = {start_id}")
    df[id_col] = range(start_id, start_id + len(df))

    return df

@register_transformer
def allocate_metric_value(df: pd.DataFrame, group_cols: list, value_col: str = 'value', **kwargs) -> pd.DataFrame:
    """
    Divides the value by the number of occurrences within a group.
    """
    if df.empty:
        return df
    missing_cols = [c for c in group_cols if c not in df.columns]
    if missing_cols:
        logger.error(f"Allocation failed: Missing columns {missing_cols}")
        return df
    counts = df.groupby(group_cols)[value_col].transform('size')
    df[value_col] = df[value_col].astype(float) / counts.replace(0, 1)
    if (counts == 0).any():
        logger.warning(f"Allocation found groups with 0 rows. This usually means the join with dim_time failed for these columns: {group_cols}")
    return df

@register_transformer
def upsert_dimension_from_redshift(
    df: pd.DataFrame, 
    redshift_table: str, 
    match_columns: list, 
    surrogate_key: str, 
    **kwargs
) -> pd.DataFrame:
    """
    Looks up existing dimension combinations in Redshift.
    - Preserves existing keys for older combinations.
    - Generates max(key) + 1 sequentially for newer combinations.
    
    Extracts database credentials from **kwargs to establish a temporary connection.
    """
    if df.empty:
        return df

    params = kwargs.get('parameters', kwargs)
    
    user = params.get('USER')
    password = params.get('PASSWORD')
    host = params.get('HOST')
    port = params.get('PORT', 5439)  # Default Redshift port is 5439
    db_name = params.get('DB_NAME')

    if not all([user, password, host, db_name]):
        raise ValueError(
            f"Provided: USER={bool(user)}, PASSWORD={bool(password)}, HOST={bool(host)}, DB_NAME={bool(db_name)}"
        )

    connection_url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"
    db_engine = create_engine(connection_url)

    cols_to_query = ", ".join([f'"{col}"' for col in match_columns + [surrogate_key]])
    query = f'SELECT {cols_to_query} FROM {redshift_table};'
    
    try:
        with db_engine.connect() as conn:
            df_redshift = pd.read_sql(query, con=conn)
        for col in match_columns:
            if col in df_redshift.columns:
                df_redshift[col] = df_redshift[col].astype(str).str.strip()
                df[col] = df[col].astype(str).str.strip()
    except Exception as e:
        print(f"Warning: Could not fetch from Redshift ({e}). Treating as empty master table.")
        df_redshift = pd.DataFrame(columns=match_columns + [surrogate_key])
    finally:
        db_engine.dispose()

    if not df_redshift.empty and df_redshift[surrogate_key].notna().any():
        max_key = int(df_redshift[surrogate_key].max())
    else:
        max_key = 0

    if surrogate_key in df.columns:
        df = df.drop(columns=[surrogate_key])

    merged_df = pd.merge(
        df, 
        df_redshift[match_columns + [surrogate_key]], 
        on=match_columns, 
        how='left'
    )

    is_new = merged_df[surrogate_key].isna()
    new_records_count = is_new.sum()

    if new_records_count > 0:
        new_keys = np.arange(max_key + 1, max_key + 1 + new_records_count, dtype=int)
        merged_df.loc[is_new, surrogate_key] = new_keys

    merged_df[surrogate_key] = merged_df[surrogate_key].astype(int)
    return merged_df

@register_transformer
def replace_keys_from_dimension_apac(
    df: pd.DataFrame, 
    dim_dfs: dict, 
    dim_table: str, 
    join_cols: list, 
    dim_id_col: str, 
    fact_fk_col: str, 
    schema: dict = None, 
    exclude_cols: list = None
) -> pd.DataFrame:
    """
    APAC-specific dimension key replacement that strictly respects 'exclude_cols'
    so shared foreign keys (like geo_key) are never accidentally dropped during multi-step lookups.
    """
    if dim_table not in dim_dfs:
        raise ValueError(f"Dimension table '{dim_table}' not found in loaded dimensions.")

    if exclude_cols is None:
        exclude_cols = []

    dim_df = dim_dfs[dim_table].copy()
    df = df.copy()
    
    for col in join_cols:
        if col in df.columns:
            if col == 'geo_key':
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(-1).astype(int)
            else:
                df[col] = df[col].astype(str).str.strip().str.upper()

        if col in dim_df.columns:
            if col == 'geo_key':
                dim_df[col] = pd.to_numeric(dim_df[col], errors='coerce').fillna(-1).astype(int)
            else:
                dim_df[col] = dim_df[col].astype(str).str.strip().str.upper()
                
    lookup_df = dim_df[list(set(join_cols + [dim_id_col]))].drop_duplicates(subset=join_cols)
    merged_df = df.merge(lookup_df, on=join_cols, how="left")
    merged_df[fact_fk_col] = merged_df[dim_id_col]
    
    # Safely drop join columns EXCEPT those listed in exclude_cols or equal to fact_fk_col
    drop_candidates = [c for c in join_cols if c not in exclude_cols]
    final_drops = [c for c in drop_candidates if c in merged_df.columns and c != fact_fk_col]
    
    return merged_df.drop(columns=final_drops, errors='ignore').reset_index(drop=True)

@register_transformer
def replace_keys_from_dimension_cala(
    df: pd.DataFrame,
    dim_table: str,
    join_cols: list,
    dim_id_col: str,
    fact_fk_col: str,
    exclude_cols: list = None,
    **kwargs
) -> pd.DataFrame:
    """
    CALA-specific dimension key replacer.
    - Ensures all join columns exist on both fact and dimension tables before merging.
    - Standardizes data types (int vs float vs str) and strips whitespace to prevent dropped rows on join.
    - Fills default values for missing keys to ensure foreign key assignment never results in NaN.
    """
    df = df.copy()
    dim_dfs = kwargs.get("dim_dfs", {})
    lookup_df = dim_dfs.get(dim_table)
    
    if lookup_df is None or lookup_df.empty:
        df[fact_fk_col] = -1
        return df

    lookup_df = lookup_df.copy()

    # Default fallback values for CALA dimension join keys
    cala_defaults = {
        'geo_key': 13,
        'destination_key': 4,
        'region_key': 3,
        'brand_cd': '',
        'campaign_name': 'Standard',
        'campaign_type': 'N/A',
        'campaign_phase': 'N/A',
        'sub_channel_name': '',
        'channel_type': '',
        'funnel_type': 'Upper Funnel'
    }

    # Step 1: Ensure missing join columns exist and normalize values across both DataFrames
    for col in join_cols:
        default_val = cala_defaults.get(col, '')
        
        if col not in df.columns:
            df[col] = default_val
        if col not in lookup_df.columns:
            lookup_df[col] = default_val

        # Fill NaNs and empty strings consistently
        df[col] = df[col].fillna(default_val).replace('', default_val)
        lookup_df[col] = lookup_df[col].fillna(default_val).replace('', default_val)

        # Standardize key data types to prevent join mismatches (e.g., int vs float vs str)
        if 'key' in col or 'id' in col:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(-1).astype(int)
            lookup_df[col] = pd.to_numeric(lookup_df[col], errors='coerce').fillna(-1).astype(int)
        else:
            df[col] = df[col].astype(str).str.strip()
            lookup_df[col] = lookup_df[col].astype(str).str.strip()

    # Step 2: Extract unique join keys from dimension
    cols_to_select = list(set(join_cols + [dim_id_col]))
    lookup_subset = lookup_df[cols_to_select].drop_duplicates()

    # Step 3: Perform Left Join
    merged_df = df.merge(lookup_subset, on=join_cols, how="left")

    # Step 4: Populate Foreign Key column with fallback for unmatched records
    if dim_id_col in merged_df.columns:
        merged_df[fact_fk_col] = merged_df[dim_id_col].fillna(-1).astype(int)
        if dim_id_col != fact_fk_col:
            merged_df = merged_df.drop(columns=[dim_id_col])

    # Step 5: Clean up excluded columns if requested
    if exclude_cols:
        cols_to_drop = [c for c in exclude_cols if c in merged_df.columns and c != fact_fk_col]
        merged_df = merged_df.drop(columns=cols_to_drop)

    return merged_df