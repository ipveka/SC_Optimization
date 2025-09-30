"""
Script for supply chain optimization using the Optimizer class.

This script demonstrates the end-to-end process of:
1. Generating sample data with multiple cutoff dates per product
2. Initializing the Optimizer
3. Running simulations to evaluate different strategies
4. Running inventory policies for the latest cutoff date
5. Comparing results, including proposed orders vs actual shipments
"""
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import sys

# Add parent directory to path to import utils
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Import utilities
from utils.optimizer import Optimizer
from utils.utils import generate_sample_data

def format_time(seconds):
    """Format seconds into hours, minutes, and seconds"""
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    if hours > 0:
        return f"{int(hours)}h {int(minutes)}m {seconds:.2f}s"
    elif minutes > 0:
        return f"{int(minutes)}m {seconds:.2f}s"
    else:
        return f"{seconds:.2f}s"

def main():
    """
    Main function to run the optimization example
    """
    print("Supply Chain Optimization Example")
    print("---------------------------------\n")
    
    # Define key parameters
    primary_keys = ['reporter_country_code', 'reporterhq_id', 'product_number']
    date_col = 'date'
    ship_col = 'shipment'
    inv_col = 'inventory'
    sales_col = 'sales'
    pred_col = 'prediction'
    
    # Generate sample data
    print("Generating sample data...")
    start_time = time.time()
    df = generate_sample_data(
        start_date="2022-01-01",
        end_date="2025-12-31",
        reporter_country_code="FR",
        reporterhq_id=12345,
        num_products=5,
        num_cutoffs=4,
        cutoff_frequency='year',
        date_freq="W",
        min_lead_time=2,
        max_lead_time=8,
        random_seed=42
    )
    data_gen_time = time.time() - start_time
    print(f"Data generation completed in {format_time(data_gen_time)}")
    
    print(f"Generated {len(df)} records")
    print(f"Products: {df['product_number'].nunique()}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Sample distribution: {df['sample'].value_counts().to_dict()}")
    
    # Define cutoff dates for train/test splits
    cutoff_dates = df['cutoff'].unique()
    print(f"Using cutoff dates for train/test splits: {cutoff_dates}")
    print("Note: Each product will be tested with all cutoff dates as separate experiments\n")
    
    # Display sample of the data
    print("\nSample data:")
    print(df.head())
    
    # Initialize optimizer
    print("\nInitializing optimizer...")
    start_time = time.time()
    optimizer = Optimizer(
        df=df,
        primary_keys=['product_number', 'reporter_country_code', 'reporterhq_id'],
        date_col='date',
        inv_col='inventory',
        ship_col='shipment',
        sales_col='sales',
        pred_col='prediction'
    )
    init_time = time.time() - start_time
    print(f"Optimizer initialized in {format_time(init_time)}")
    
    # Run simulations for different strategies
    print("\nRunning simulations for different strategies...")
    print("Note: Each product-cutoff combination is simulated independently")
    
    # Define strategies
    strategies = ['simple', 'reorder_point', 'min_max']
    strategy_times = {}
    
    # Run each strategy simulation
    for strategy in strategies:
        print(f"Simulating {strategy} strategy...")
        start_time = time.time()
        
        # Check if lead_time column exists in the dataframe
        lead_time_param = 'lead_time' if 'lead_time' in df.columns else None
        
        optimizer.run_simulation(
            strategy=strategy,
            service_level=0.95,
            method='z_score',
            order_quantity_method='fixed',
            periods=4,
            lead_time_col=lead_time_param,
            moving_average_weeks=13
        )
        strategy_time = time.time() - start_time
        strategy_times[strategy] = strategy_time
        print(f"{strategy} strategy simulation completed in {format_time(strategy_time)}")
    
    # Compare strategies including actual shipments as baseline
    print("\nComparing strategies (including actual shipments as baseline):")
    start_time = time.time()
    comparison = optimizer.compare_strategies(
        strategies=strategies,
        skip_simulation=True  # Skip re-running simulations
    )
    summary = optimizer.get_summary_results()
    compare_time = time.time() - start_time
    print(f"Strategy comparison completed in {format_time(compare_time)}")
    
    # Create results directory if it doesn't exist
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Save the comparison results as Excel
    comparison_path = os.path.join(results_dir, 'strategy_comparison.xlsx')
    comparison.to_excel(comparison_path, index=False)
    print(f"Detailed comparison results saved to {comparison_path}")
    
    # Save the summary results as Excel
    summary_path = os.path.join(results_dir, 'strategy_summary.xlsx')
    summary.to_excel(summary_path, index=False)
    print(f"Summary results saved to {summary_path}")
    
    # Analyze order accuracy for each strategy compared to actual shipments
    print("\nOrder Accuracy Analysis:")
    for strategy in strategies:
        strategy_metrics = comparison[comparison['strategy'] == strategy]
        print(f"{strategy} strategy:")
        print(f"  - Total Shipments: {strategy_metrics['total_shipments'].sum()}")
        print(f"  - Average Inventory: {strategy_metrics['avg_inventory'].mean():.2f}")
        print(f"  - Stockout Instances: {strategy_metrics['stockout_instances'].sum()}")
        print(f"  - Inventory Turnover: {strategy_metrics['inventory_turnover'].mean():.2f}")
        print(f"  - Total Orders: {strategy_metrics['total_orders'].sum()}")
    
    # Run inventory policies for the latest cutoff
    print("\nCalculating inventory policies for the latest cutoff...")
    latest_cutoff = cutoff_dates[-1]
    
    # Filter for the latest cutoff
    latest_df = df[df['cutoff'] == latest_cutoff].copy()
    
    # Debug: Check columns in latest_df
    print("\nColumns in latest cutoff data:")
    print(latest_df.columns.tolist())
    print(f"Number of rows in latest cutoff data: {len(latest_df)}")
    
    # Check if there's data for the latest cutoff
    if latest_df.empty:
        print(f"No data found for the latest cutoff date: {latest_cutoff}")
        print("Skipping latest cutoff policies calculation")
        latest_policies_time = 0
    else:
        # Create optimizer for the latest cutoff
        start_time = time.time()
        latest_optimizer = Optimizer(
            df=latest_df,
            primary_keys=['product_number', 'reporter_country_code', 'reporterhq_id'],
            date_col='date',
            inv_col='inventory',
            ship_col='shipment',
            sales_col='sales',
            pred_col='prediction'
        )
        
        # Run policies for the latest cutoff
        print(f"Running policies for the latest cutoff date: {latest_cutoff}")
        latest_optimizer.run_policies(
            service_level=0.95,
            method='z_score',
            lead_time_col=lead_time_param,
            order_quantity_method='fixed',
            periods=4
        )
        latest_policies_time = time.time() - start_time
        print(f"Latest cutoff policies completed in {format_time(latest_policies_time)}")
    
    # Simulate orders for the latest cutoff using the create_orders function
    print("\nSimulating orders for the latest cutoff...")
    order_times = {}
    
    # Check if there's data for the latest cutoff
    if latest_df.empty:
        print(f"No data found for the latest cutoff date: {latest_cutoff}")
        print("Skipping orders simulation for the latest cutoff")
    else:
        for strategy in strategies:
            print(f"Creating orders for {strategy} strategy...")
            start_time = time.time()
            
            # Create orders for this strategy
            latest_optimizer.create_orders(latest_optimizer.df, strategy=strategy)
            
            order_time = time.time() - start_time
            order_times[strategy] = order_time
            print(f"{strategy} orders created in {format_time(order_time)}")
    
    # Save the latest optimizer data with policies as Excel
    if not latest_df.empty:
        latest_results_path = os.path.join(results_dir, 'proposed_future_orders.xlsx')
        latest_optimizer.df.to_excel(latest_results_path, index=False)
        print(f"Latest optimizer data with policies saved to {latest_results_path}")
    
    # Print execution time summary
    print("\nExecution Time Summary:")
    print(f"Data generation:        {format_time(data_gen_time)}")
    print(f"Optimizer initialization:{format_time(init_time)}")
    for strategy, time_taken in strategy_times.items():
        print(f"{strategy} strategy:        {format_time(time_taken)}")
    print(f"Strategy comparison:    {format_time(compare_time)}")
    print(f"Latest cutoff policies: {format_time(latest_policies_time)}")
    
    if not latest_df.empty:
        for strategy, time_taken in order_times.items():
            print(f"{strategy} orders creation: {format_time(time_taken)}")
    
    total_time = (data_gen_time + init_time + sum(strategy_times.values()) + compare_time + latest_policies_time)
    if not latest_df.empty:
        total_time += sum(order_times.values())
    print(f"Total execution time:   {format_time(total_time)}")
    
    print("\nOptimization example completed successfully!")

if __name__ == "__main__":
    main()