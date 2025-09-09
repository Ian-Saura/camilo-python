"""
Quotation Processing System
Processes product catalog and customer orders to generate quotations with stock validation and pricing calculations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
DEFAULT_VAT_RATE = 0.19
CATALOG_PATH = "cotizacion/catalogo_productos_raw.csv"
ORDER_PATH = "cotizacion/pedido_cliente.csv"
OUTPUT_PATH = "cotizacion_simple.csv"

# Columns to remove from catalog
COLUMNS_TO_REMOVE = ["Cold_Chain", "Lead_Time_Days", "Warranty_Months", "Brand"]

# Required columns for processing
REQUIRED_ORDER_COLUMNS = ["Product_ID", "Requested_Qty"]
REQUIRED_CATALOG_COLUMNS = ["Product_ID", "Unit_Price_COP", "Stock"]


def load_data(catalog_path: str, order_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load catalog and order data from CSV files.

    Args:
        catalog_path: Path to the product catalog CSV file
        order_path: Path to the customer order CSV file

    Returns:
        Tuple of (catalog_dataframe, order_dataframe)

    Raises:
        FileNotFoundError: If either file doesn't exist
        pd.errors.EmptyDataError: If files are empty or malformed
    """
    try:
        logger.info(f"Loading catalog from {catalog_path}")
        catalog_df = pd.read_csv(catalog_path, encoding="utf-8")

        logger.info(f"Loading order from {order_path}")
        order_df = pd.read_csv(order_path, encoding="utf-8")

        logger.info(f"Loaded {len(catalog_df)} catalog items and {len(order_df)} order items")
        return catalog_df, order_df

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise
    except pd.errors.EmptyDataError as e:
        logger.error(f"Empty or malformed CSV file: {e}")
        raise


def clean_catalog_data(catalog_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize catalog data.

    Args:
        catalog_df: Raw catalog dataframe

    Returns:
        Cleaned catalog dataframe
    """
    logger.info("Cleaning catalog data")
    df = catalog_df.copy()

    # Standardize text columns to lowercase
    text_columns = ['Category', 'Product_Name', 'Currency']
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

    # Clean and convert price column
    if 'Unit_Price_COP' in df.columns:
        df['Unit_Price_COP'] = (
            df['Unit_Price_COP']
            .astype(str)
            .str.replace('.', '', regex=False)  # Remove thousand separators
            .str.replace(',', '', regex=False)  # Remove decimal commas
            .str.extract(r'(\d+)', expand=False)  # Extract only digits
            .astype(float)
        )

    # Remove unnecessary columns
    existing_columns = [col for col in COLUMNS_TO_REMOVE if col in df.columns]
    if existing_columns:
        df = df.drop(columns=existing_columns)
        logger.info(f"Removed columns: {existing_columns}")

    # Remove duplicates
    initial_count = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_count - len(df)
    if duplicates_removed > 0:
        logger.info(f"Removed {duplicates_removed} duplicate rows")

    return df

def validate_columns(df: pd.DataFrame, required_columns: List[str], df_name: str) -> None:
    """
    Validate that required columns exist in dataframe.

    Args:
        df: Dataframe to validate
        required_columns: List of required column names
        df_name: Name of the dataframe for error messages

    Raises:
        KeyError: If any required column is missing
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns in {df_name}: {missing_columns}")


def merge_data(catalog_df: pd.DataFrame, order_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge catalog and order data on Product_ID.

    Args:
        catalog_df: Cleaned catalog dataframe
        order_df: Order dataframe

    Returns:
        Merged dataframe
    """
    logger.info("Merging catalog and order data")
    merged_df = catalog_df.merge(order_df, on="Product_ID", how="inner")

    logger.info(f"Merged data contains {len(merged_df)} rows")
    return merged_df


def validate_stock(order_df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate stock availability against requested quantities.

    Args:
        order_df: Dataframe with order and stock information

    Returns:
        Dataframe containing items with insufficient stock
    """
    logger.info("Validating stock availability")

    # Ensure numeric types
    for col in ['Requested_Qty', 'Stock']:
        if col in order_df.columns:
            order_df[col] = pd.to_numeric(order_df[col], errors='coerce')

    # Fill NaN stock values with 0
    order_df['Stock'] = order_df['Stock'].fillna(0)

    # Find items with insufficient stock
    insufficient_stock = order_df[order_df['Stock'] < order_df['Requested_Qty']].copy()
    insufficient_stock['Shortage'] = (
        insufficient_stock['Requested_Qty'] - insufficient_stock['Stock']
    ).astype(int)

    if not insufficient_stock.empty:
        logger.warning(f"Found {len(insufficient_stock)} items with insufficient stock")
        print("\nProducts with insufficient stock:")
        display_columns = ["Product_ID", "Product_Name", "Requested_Qty", "Stock", "Shortage"]
        available_columns = [col for col in display_columns if col in insufficient_stock.columns]
        print(insufficient_stock[available_columns].to_string(index=False))
    else:
        logger.info("All items have sufficient stock")
        print("✓ All items have sufficient stock")

    return insufficient_stock


def calculate_quotation_totals(order_df: pd.DataFrame, default_vat_rate: float = DEFAULT_VAT_RATE) -> Tuple[dict, pd.DataFrame]:
    """
    Calculate quotation totals including VAT.

    Args:
        order_df: Order dataframe with pricing information
        default_vat_rate: Default VAT rate if not provided in data

    Returns:
        Tuple of (totals_dict, dataframe_with_totals)
    """
    logger.info("Calculating quotation totals")
    df = order_df.copy()

    # Ensure numeric types for calculations
    numeric_columns = ['Requested_Qty', 'Unit_Price_COP']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Handle VAT rate
    if 'VAT_Rate' not in df.columns:
        df['VAT_Rate'] = default_vat_rate
    df['VAT_Rate'] = df['VAT_Rate'].fillna(default_vat_rate)

    # Calculate line totals
    df['Line_Subtotal'] = df['Requested_Qty'] * df['Unit_Price_COP']
    df['Line_VAT'] = df['Line_Subtotal'] * df['VAT_Rate']
    df['Line_Total'] = df['Line_Subtotal'] + df['Line_VAT']

    # Calculate overall totals
    totals = {
        'subtotal': int(df['Line_Subtotal'].sum()),
        'vat': int(df['Line_VAT'].sum()),
        'total': int(df['Line_Total'].sum())
    }

    return totals, df


def format_currency(amount: float) -> str:
    """
    Format currency amount with Colombian peso formatting.

    Args:
        amount: Numeric amount

    Returns:
        Formatted currency string
    """
    return f"{amount:,.0f}".replace(",", ".")


def display_quotation_summary(totals: dict) -> None:
    """
    Display quotation summary with formatted totals.

    Args:
        totals: Dictionary containing subtotal, vat, and total amounts
    """
    print("\n" + "="*50)
    print("QUOTATION SUMMARY")
    print("="*50)
    print(f"Subtotal: {format_currency(totals['subtotal'])} COP")
    print(f"VAT ({DEFAULT_VAT_RATE*100:.0f}%): {format_currency(totals['vat'])} COP")
    print(f"TOTAL:    {format_currency(totals['total'])} COP")
    print("="*50)


def save_quotation_file(df: pd.DataFrame, output_path: str) -> None:
    """
    Save quotation data to CSV file.

    Args:
        df: Dataframe with quotation data
        output_path: Path to save the CSV file
    """
    output_columns = [
        "Product_ID", "Product_Name", "Requested_Qty", "Unit_Price_COP",
        "VAT_Rate", "Line_Subtotal", "Line_VAT", "Line_Total",
        "Supplier_Name", "City"
    ]

    available_columns = [col for col in output_columns if col in df.columns]
    df[available_columns].to_csv(output_path, index=False)
    logger.info(f"Quotation saved to {output_path}")


def main():
    """
    Main function to process quotation from catalog and order data.
    """
    try:
        # Load data
        catalog_df, order_df = load_data(CATALOG_PATH, ORDER_PATH)

        # Clean catalog data
        catalog_df = clean_catalog_data(catalog_df)

        # Validate required columns
        validate_columns(order_df, REQUIRED_ORDER_COLUMNS, "order data")
        validate_columns(catalog_df, REQUIRED_CATALOG_COLUMNS, "catalog data")

        # Merge data
        merged_df = merge_data(catalog_df, order_df)

        # Validate stock
        insufficient_stock = validate_stock(merged_df)
        stock_ok = insufficient_stock.empty

        # Calculate totals
        totals, quotation_df = calculate_quotation_totals(merged_df)

        # Display results
        display_quotation_summary(totals)
        save_quotation_file(quotation_df, OUTPUT_PATH)

        print("\n✓ Quotation processed successfully")
        print(f"✓ Output saved to {OUTPUT_PATH}")

        return stock_ok, totals, quotation_df

    except Exception as e:
        logger.error(f"Error processing quotation: {e}")
        print(f"❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
