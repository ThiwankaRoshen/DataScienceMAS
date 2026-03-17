import json
import sys
import io
from pathlib import Path
from typing import Any
 
import pandas as pd
import numpy as np

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("ds-tools-server")

_datasets: dict[str, pd.DataFrame] = {} #only for dev
def _get_df(name: str) -> pd.DataFrame | None:
    return _datasets.get(name)

@mcp.tool()
def load_dataset(file_path: str, name: str="dataset")->str:
    """
    Load a CSV or Parquet file into memory and cache it by name.
    Returns a summary of the loaded data so the agent knows what it's working with.
    
    Args:
        file_path: Path to the CSV or Parquet file.
        name: Alias to references this dataset in subsequent tool calls.
    """
    
    path = Path(file_path)
    if not path.exists():
        return json.dumps(
            {
                "error":f"File not found: {file_path}"
            }
        )
    
    try:
        if path.suffix == ".parquet":
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(path)

        _datasets[name] = df
        
        return json.dumps(
            {
                "status": "loaded",
                "name": name,
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": df.columns.tolist(),
                "dtypes": df.dtypes.astype(str).to_dict(),
                "memory_mb": round(df.memory_usage(deep=True).sum()/1e6, 3)
            }
        )
    except Exception as e:
        return json.dumps({"error": str(e)})
    
    
@mcp.tool()
def profile_data(name: str="dataset")->str:
    """
    Comprehensive profile of a loaded dataset.
    Returns: shape, column types, missing value counts/percentages,
    descriptive statistics (mean, std, quartiles), and value counts for categoricals
    
    Args:
        name: Dataset alias (set during load_dataset).
    """
    
    df = _get_df(name)
    
    if df is None:
        return json.dumps(
            {
                "error": f"Dataset '{name}' is not loaded. Call load_dataset first."
            }
        )
        
    profile = {
        "name": name,
        "shape": {"rows": len(df), "columns": len(df.columns)},
        "columns": {}
    }
    
    for col in df.columns:
        col_info: dict[str, Any] = {
            "dtype": str(df[col].dtype),
            "null_count": int(df[col].isna().sum()),
            "null_pct": round(df[col].isna()*100, 2),
            "unique_count": int(df[col].nunique()),
        }
        
        if pd.api.types.is_numeric_dtype(df[col]):
            desc = df[col].describe()
            col_info["stats"] = {
                k: round(float(v), 4) for k,v in desc.items() if not pd.isna(v) 
            }
        else:
            top = df[col].value_counts().head(5)
            col_info["top_values"] = top.to_dict()
        
        profile["columns"][col] = col_info

    total_cells = len(df) * len(df.columns)
    missing_cells = df.isna().sum().sum()
    profile["quality_score"] = round((1-missing_cells/total_cells)*100, 2)
    
    return json.dumps(profile, default=str)


@mcp.tool
def compute_correlations(name: str="dataset", method: str="pearson")->str:
    """
    Compute pairwise correlations for all numeric columns.
    Highlights strong correlations(|r| > 0.7) that may indicate multicollinearity.
    
    Args:
        name: Dataset alias.
        method: 'pearson', 'spearman' or 'kendall'.
    """
    
    df = _get_df(name)
    if df is None:
        return json.dumps({"error": f"Dataset '{name}' not loaded."})
    
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return json.dumps({"error": "No numeric columns found."})
    
    corr = numeric.corr(method=method).round(4)
    
    strong = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i+1, len(cols)):
            r = corr.iloc[i,j]
            if abs(r) > 0.5:
                strong.append({
                    "col_a" : cols[i],
                    "col_b" : cols[j],
                    "r": round(float(r), 4),
                    "strength": "strong" if abs(r)>0.7 else "moderate",
                })
    return json.dumps({
        "method": method,
        "matrix": corr.to_dict(),
        "notable_pairs": sorted(strong, key=lambda x: abs(x["r"]), reverse=True)
    })
    
@mcp.tool()
def detect_outliers(name: str="dataset")->str:
    """
    Detect outliers in numeric columns using the IQR method (1.5xIQR fence).
    Returns per-column outlier counts, percentage, and example values.
    
    Args:
        name: Dataset alias.
    """
    
    df = _get_df(name)
    if df is None:
        return json.dumps({"error": f"Dataset '{name}' not loaded."})
    
    results = {}
    numeric = df.select_dtypes(include="number")
    
    for col in numeric.columns:
        series = df[col].dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = series[(series < lower)|(series > upper)]
        results[col]={
            "outlier_count": int(len(outliers)),
            "outlier_pct": round(len(outliers)/len(series)*100, 2),
            "fence_lower": round(float(lower), 4),
            "fence_upper": round(float(upper), 4),
            "example_outlers": outliers.head(5).round(2).tolist(),
        }
        
    return json.dumps(results)

@mcp.tool()
def get_column_stats(name:str, column:str)->str:
    """
    Deep statistics for a single column: distribution shape, skewness, 
    kurtosis, mode, and recommendations for transformations
    
    Args: 
        name: Dataset alias.
        column: Column name to analyze.
    """
    
    df = _get_df(name)
    if df is None:
        return json.dumps({"error": f"Dataset '{name}' not loaded."})
    if column not in df.columns:
        return json.dumps({"error": f"Column '{column}' not found."})
    
    series = df[column].dropna()
    result: dict[str, Any] = {
        "column": column,
        "dtype": str(df[column].dtype),
        "count": int(len(series)),
        "missing": int(df[column].isna().sum())
    }
    
    if pd.api.types.is_numeric_dtype(series):
        result.update({
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "skewness": round(float(series.skew()), 4),
            "kurtosis": round(float(series.kurt()), 4),
            "q1": round(float(series.quantile(0.25)), 4),
            "q3": round(float(series.quantile(0.75)), 4),
        })
        skew = abs(series.skew())
        suggestions = []
        if skew > 1.0 and series.min() > 0:
            suggestions.append("log transform recommended (high positive skew)")
        if skew > 0.5:
            suggestions.append("consider sqrt or Box-Cox transform")
        result["transformation_suggestions"] = suggestions
    else:
        vc = series.value_counts()
        result.update({
            "unique_values": int(series.nunique()),
            "most_common": vc.head(5).to_dict(),
            "least_common": vc.tail(3).to_dict(),
        })
    
    return json.dumps(result, default=str)


@mcp.tool()
def suggest_features(name: str="dataset", target_column: str="default")->str:
    """
    Analyze the dataset and suggest feature engineering strategies.
    Looks at: distributions needing transforms, high-cardinality categoricals,
    potential interaction features, and columns to drop.
    
    Args:
        name: Dataset alias.
        target_column: The prediction target column name.
    """
    
    df = _get_df(name)
    if df is None:
        return json.dumps({"error": f"Dataset '{name}' not loaded."})
    
    suggestions = {
        "transforms": [],
        "encoding": [],
        "interactions": [],
        "drop_candidates": [],
        "target_info": {},
    }
    
    if target_column in df.columns:
        vc = df[target_column].value_counts(normalize=True)
        suggestions["target_info"] = {
            "column": target_column,
            "distribution": vc.round(4).to_dict(),
            "is_imbalanced": bool(vc.min() < 0.2),
        }
        
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    
    for col in numeric_cols:
        if col == target_column:
            continue
        s = df[col].dropna()
        if s.min() > 0 and abs(s.skew()) > 1.0:
            suggestions["transforms"].append({
                "column": col,
                "action": f"log1p({col})",
                "reason": f"skewness={round(float(s.skew()), 2)}",
            })
    
    for col in cat_cols:
        n_unique = df[col].nunique()
        if n_unique <= 5:
            suggestions["encoding"].append({
                "column": col, "strategy": "one_hot",
                "unique_values": n_unique,
            })
        elif n_unique <= 20:
            suggestions["encoding"].append({
                "column": col, "strategy": "target_encoding",
                "unique_values": n_unique,
            })
        else:
            # There is an edge case when the column is in the object type but its should be a numerical columns 
            suggestions["drop_candidates"].append({
                "column": col,
                "reason": f"too many categories ({n_unique}) — consider grouping",
            })
    # Potential interaction features
    suggestions["interactions"].append("Try these potential interaction features if the columns are existing\n"
                                       "loan_to_income_ratio = loan_amount / income\n"
                                        "employment_start_age = age - employment_years\n"
                                        "credit_risk_score = credit_score / loan_amount * 1000")
    
    return json.dumps(suggestions)

@mcp.resource("dataset://{name}/summary")
def dataset_summary(name: str)-> str:
    """
    Returns a concise text summary of the loaded dataset.
    """
    df = _get_df(name)
    if df is None:
        return f"Dataset '{name}' is not loaded."
    
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    missing_cols = df.columns[df.isna().any()].tolist()
    
    lines = [
        f"Dataset: {name}",
        f"Shape: {len(df)} rows × {len(df.columns)} columns",
        f"Numeric columns ({len(numeric_cols)}): {', '.join(numeric_cols)}",
        f"Categorical columns ({len(cat_cols)}): {', '.join(cat_cols)}",
        f"Columns with missing data: {', '.join(missing_cols) if missing_cols else 'none'}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run(transport="stdio")