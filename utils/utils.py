"""
Utilities for generating sample data for supply chain optimization examples.
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_sample_data(
    start_date="2022-01-01",
    end_date="2025-12-31",
    reporter_country_code="FR",
    reporterhq_id=12345,
    product_numbers=None,
    num_products=3,
    cutoff_dates=None,
    num_cutoffs=3,
    cutoff_frequency='yearly',
    date_freq="W",
    min_lead_time=2,
    max_lead_time=8,
    random_seed=42
):
    """
    Generate sample supply chain data for optimization examples.
    
    Args:
        start_date (str): Start date for the data
        end_date (str): End date for the data
        reporter_country_code (str): Country code for the reporter
        reporterhq_id (int): Reporter HQ ID
        product_numbers (list, optional): List of product numbers to generate data for.
                                         If None, will generate based on num_products.
        num_products (int): Number of products to generate if product_numbers is None
        cutoff_dates (list, optional): List of cutoff dates for train/test split.
                                      If None, will generate based on num_cutoffs and cutoff_frequency.
        num_cutoffs (int): Number of cutoff dates to generate if cutoff_dates is None
        cutoff_frequency (str): Frequency for generating cutoff dates ('yearly', 'quarterly', 'monthly')
        date_freq (str): Frequency for generating dates (default: 'W' for weekly)
        min_lead_time (int): Minimum lead time in weeks
        max_lead_time (int): Maximum lead time in weeks
        random_seed (int): Random seed for reproducibility
        
    Returns:
        pd.DataFrame: Generated sample data
    """
    # Set random seed for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # Generate product numbers if not provided
    if product_numbers is None:
        product_numbers = [f"P{i+1:03d}" for i in range(num_products)]
    
    # Generate cutoff dates if not provided
    if cutoff_dates is None:
        # Determine frequency for cutoff dates
        if cutoff_frequency == 'yearly':
            freq = 'YS'  # Year start
        elif cutoff_frequency == 'quarterly':
            freq = 'QS'  # Quarter start
        elif cutoff_frequency == 'monthly':
            freq = 'MS'  # Month start
        else:
            freq = 'YS'  # Default to yearly
        
        # Generate cutoff dates
        cutoff_start = pd.Timestamp(start_date) + pd.DateOffset(years=1)  # Start cutoffs 1 year after start_date
        cutoff_end = pd.Timestamp(end_date) - pd.DateOffset(months=6)  # End cutoffs 6 months before end_date
        
        # Generate a range of potential cutoff dates
        potential_cutoffs = pd.date_range(start=cutoff_start, end=cutoff_end, freq=freq)
        
        # Select num_cutoffs evenly spaced cutoff dates
        if len(potential_cutoffs) <= num_cutoffs:
            cutoff_dates = potential_cutoffs
        else:
            # Calculate indices for evenly spaced cutoffs
            indices = np.linspace(0, len(potential_cutoffs) - 1, num_cutoffs, dtype=int)
            cutoff_dates = [potential_cutoffs[i] for i in indices]
    
    # Convert cutoff_dates to list of strings for consistency
    cutoff_dates = [str(cutoff) for cutoff in cutoff_dates]
    
    # Generate date range
    date_range = pd.date_range(start=start_date, end=end_date, freq=date_freq)
    
    # Initialize data rows
    data_rows = []
    
    # Generate data for each product and cutoff date
    for product in product_numbers:
        # Base inventory and sales parameters for this product
        base_inventory = random.randint(50, 200)
        base_sales = random.randint(10, 30)
        inventory_volatility = random.uniform(0.1, 0.3)
        sales_volatility = random.uniform(0.2, 0.4)
        
        # Generate lead time for this product
        lead_time = random.randint(min_lead_time, max_lead_time)
        
        for cutoff_date in cutoff_dates:
            # Get cutoff timestamp
            cutoff_ts = pd.Timestamp(cutoff_date)
            
            # Get the year of the cutoff date
            cutoff_year = cutoff_ts.year
            
            # Calculate the end of the year for this cutoff
            end_of_year = pd.Timestamp(f"{cutoff_year}-12-31")
            
            # Generate data for each date
            for date in date_range:
                # Create primary key
                primary_key = f"{reporter_country_code}_{reporterhq_id}_{product}"
                
                # Determine if this is the latest cutoff
                is_latest_cutoff = cutoff_date == cutoff_dates[-1]
                
                # Generate time-dependent values with some randomness
                t = (date - pd.Timestamp(start_date)).days / 365.25  # Time in years
                seasonal_factor = 1 + 0.2 * np.sin(2 * np.pi * t)  # Seasonal pattern
                trend_factor = 1 + 0.1 * t  # Slight upward trend
                
                # Add some randomness
                random_factor = np.random.normal(1, inventory_volatility)
                
                # Calculate inventory (with some randomness)
                inventory = int(base_inventory * seasonal_factor * trend_factor * random_factor)
                
                # Add some randomness for sales
                sales_random = np.random.normal(1, sales_volatility)
                
                # Calculate sales (with some randomness)
                sales = int(base_sales * seasonal_factor * trend_factor * sales_random)
                
                # Calculate shipment (with some randomness)
                shipment_factor = np.random.normal(1, 0.3)
                shipment = int(max(0, sales * 1.05 * shipment_factor))  # Slightly more than sales
                
                # Add prediction (with error)
                prediction_error = np.random.normal(1, 0.2)
                prediction = max(0, int(sales * prediction_error))
                
                # Determine sample type based on cutoff dates
                sample = 'train' if date <= cutoff_ts else 'test'
                
                # Skip test data that is not from the same year as the cutoff
                if sample == 'test' and (date.year != cutoff_year or date > end_of_year):
                    continue
                
                # For the latest cutoff, set values to NA for test data
                if is_latest_cutoff and sample == 'test':
                    inventory = np.nan
                    sales = np.nan
                    shipment = np.nan
                    # Keep prediction for future planning
                
                # Add row to data
                data_rows.append({
                    'date': date,
                    'reporter_country_code': reporter_country_code,
                    'reporterhq_id': reporterhq_id,
                    'product_number': product,
                    'primary_key': primary_key,
                    'shipment': shipment,
                    'inventory': inventory,
                    'sales': sales,
                    'prediction': prediction,
                    'cutoff': cutoff_date,
                    'sample': sample,
                    'lead_time': lead_time
                })
    
    # Create DataFrame
    df = pd.DataFrame(data_rows)
    
    # Sort by product, cutoff, and date
    df = df.sort_values(['product_number', 'cutoff', 'date'])
    
    return df

def split_data_by_cutoff(df, cutoff_date):
    """
    Split data into train and test sets based on a cutoff date.
    
    Args:
        df (pd.DataFrame): Input DataFrame
        cutoff_date (str): Cutoff date for splitting
        
    Returns:
        tuple: (train_df, test_df)
    """
    # Convert cutoff to timestamp if it's a string
    if isinstance(cutoff_date, str):
        cutoff_date = pd.Timestamp(cutoff_date)
    
    # Split data
    train_df = df[df['date'] < cutoff_date].copy()
    test_df = df[df['date'] >= cutoff_date].copy()
    
    # Set sample column
    train_df['sample'] = 'train'
    test_df['sample'] = 'test'
    
    return train_df, test_df

def save_sample_data(df, filepath):
    """
    Save sample data to CSV file.
    
    Args:
        df (pd.DataFrame): DataFrame to save
        filepath (str): Path to save the file
        
    Returns:
        None
    """
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")

def load_csv_data(filepath, date_col='date', cutoff_col='cutoff'):
    """
    Load data from CSV file with proper date parsing.
    
    Args:
        filepath (str): Path to the CSV file
        date_col (str): Name of the date column
        cutoff_col (str): Name of the cutoff column
        
    Returns:
        pd.DataFrame: Loaded data
    """
    # Load data
    df = pd.read_csv(filepath)
    
    # Convert date columns to datetime
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    
    if cutoff_col in df.columns:
        df[cutoff_col] = pd.to_datetime(df[cutoff_col])
    
    return df
