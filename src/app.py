"""
Supply Chain Optimization Streamlit App

This app demonstrates the end-to-end process of:
1. Loading/generating supply chain data
2. Running simulations to evaluate different strategies
3. Optimizing inventory policies for the latest cutoff date
4. Visualizing projected inventory levels and strategy performance
"""
import sys
import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# Import utilities
from utils.optimizer import Optimizer
from utils.utils import generate_sample_data, load_csv_data
from utils.config import get_data
from utils.app_utils import (
    load_sample_data,
    load_uploaded_data,
    validate_uploaded_data,
    initialize_optimizer,
    run_optimization,
    run_simulations,
    get_latest_cutoff,
    filter_for_latest_cutoff,
    plot_inventory_levels,
    plot_strategy_comparison,
    plot_time_series,
    display_data_summary,
    display_time_series_tabs,
    display_policy_results,
    display_simulation_results,
    download_excel_button,
    format_metric_name,
    get_metric_description,
    display_projected_inventory,
    get_available_tables,
    query_database
)

# Set page config
st.set_page_config(
    page_title="Supply Chain Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# App title and description
st.title("Supply Chain Optimization Dashboard")
st.markdown("""
This interactive dashboard demonstrates supply chain optimization techniques for inventory management.
The process involves:

1. **Simulation**: Evaluate different strategies using historical data with multiple cutoff dates
2. **Optimization**: Apply the best strategy to the latest data for future planning
3. **Visualization**: Explore projected inventory levels and performance metrics
""")

# Initialize session state
if 'optimizer' not in st.session_state:
    st.session_state.optimizer = None
if 'comparison_results' not in st.session_state:
    st.session_state.comparison_results = None
if 'simulation_run' not in st.session_state:
    st.session_state.simulation_run = False
if 'optimization_run' not in st.session_state:
    st.session_state.optimization_run = False

# Sidebar for configuration
st.sidebar.title("Configuration")

# Data section
st.sidebar.header("Data Settings")
data_source = st.sidebar.radio("Data Source", ["Sample Data", "Upload CSV", "Database"])

if data_source == "Sample Data":
    # Sample data configuration
    st.sidebar.subheader("Sample Configuration")
    num_products = st.sidebar.slider("Number of Products", min_value=1, max_value=10, value=1)
    num_cutoffs = st.sidebar.slider("Number of Cutoff Dates", min_value=1, max_value=5, value=3)
    cutoff_frequency = st.sidebar.selectbox(
        "Cutoff Frequency", 
        options=["yearly", "quarterly", "monthly"],
        index=0
    )
    
    # Load sample data
    df = load_sample_data(
        num_products=num_products,
        num_cutoffs=num_cutoffs,
        cutoff_frequency=cutoff_frequency
    )
    
    # Display data summary in sidebar
    st.sidebar.success(f"Loaded sample data with {len(df)} records")
elif data_source == "Upload CSV":
    # CSV upload
    uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])
    
    if uploaded_file is not None:
        # Load uploaded data
        df = load_uploaded_data(uploaded_file)
        
        # Validate required columns
        required_columns = [
            'reporter_country_code', 'reporterhq_id', 'product_number',
            'date', 'shipment', 'inventory', 'sales', 'prediction',
            'cutoff', 'sample'
        ]
        
        if df is not None and validate_uploaded_data(df, required_columns):
            st.sidebar.success(f"Loaded {len(df)} records from uploaded file")
        else:
            # Use sample data as fallback
            st.sidebar.warning("Using sample data as fallback")
            df = load_sample_data()
    else:
        # Use sample data if no file uploaded
        st.sidebar.info("Please upload a CSV file or use sample data")
        df = load_sample_data()
else:  # Database option
    # Database configuration
    st.sidebar.subheader("Database Configuration")
    
    # Table selection
    available_tables = get_available_tables()
    table = st.sidebar.selectbox(
        "Select Table",
        options=available_tables,
        index=0 if 'E2E_Optim_Forecast' in available_tables else 0
    )
    
    # Simple filter option
    use_filter = st.sidebar.checkbox("Add filter")
    filter_column = None
    filter_value = None
    
    if use_filter:
        filter_column = st.sidebar.text_input("Filter column")
        filter_value = st.sidebar.text_input("Filter value")
    
    # Query button
    query_button = st.sidebar.button("Load Data from Database")
    
    if query_button:
        # Check if we have spark available
        if 'spark' not in globals() and 'spark' not in locals():
            st.sidebar.warning("Spark session not available. Using simulation data.")
            
            # Simulate query results for demonstration
            df = generate_sample_data(
                start_date="2023-01-01",
                end_date="2023-12-31",
                reporter_country_code="US",
                reporterhq_id=54321,
                num_products=2,
                num_cutoffs=1
            )
            
            if filter_column and filter_value and filter_column in df.columns:
                try:
                    # Try numeric filter
                    df = df[df[filter_column] == float(filter_value)]
                except ValueError:
                    # Use string filter
                    df = df[df[filter_column] == filter_value]
            
            st.sidebar.success(f"Loaded {len(df)} records from database (simulated)")
        else:
            # Execute actual query using Spark
            result_df = query_database(
                spark,
                table=table,
                filter_column=filter_column if filter_column else None,
                filter_value=filter_value if filter_value else None
            )
            
            if result_df is not None:
                df = result_df
                st.sidebar.success(f"Loaded {len(df)} records from database")
            else:
                st.sidebar.error("Failed to load data from database")
                df = load_sample_data()
    else:
        # Default to sample data until query is executed
        df = load_sample_data()
        st.sidebar.info("Click 'Load Data from Database' to fetch data")

# Column mapping
st.sidebar.header("Column Mapping")

# Default column names
default_columns = {
    'date': 'date',
    'shipment': 'shipment',
    'inventory': 'inventory',
    'sales': 'sales',
    'prediction': 'prediction',
    'cutoff': 'cutoff'
}

# Get column names from the data if available
if 'df' in locals() and df is not None:
    date_col = st.sidebar.selectbox("Date Column", options=df.columns.tolist(), 
                                   index=df.columns.get_loc(default_columns['date']) if default_columns['date'] in df.columns else 0,
                                   key="date_col_selectbox")
    
    ship_col = st.sidebar.selectbox("Shipment Column", options=df.columns.tolist(), 
                                   index=df.columns.get_loc(default_columns['shipment']) if default_columns['shipment'] in df.columns else 0,
                                   key="ship_col_selectbox")
    
    inv_col = st.sidebar.selectbox("Inventory Column", options=df.columns.tolist(), 
                                  index=df.columns.get_loc(default_columns['inventory']) if default_columns['inventory'] in df.columns else 0,
                                  key="inv_col_selectbox")
    
    sales_col = st.sidebar.selectbox("Sales Column", options=df.columns.tolist(), 
                                    index=df.columns.get_loc(default_columns['sales']) if default_columns['sales'] in df.columns else 0,
                                    key="sales_col_selectbox")
    
    pred_col = st.sidebar.selectbox("Prediction Column", options=df.columns.tolist(), 
                                   index=df.columns.get_loc(default_columns['prediction']) if default_columns['prediction'] in df.columns else 0,
                                   key="pred_col_selectbox")
    
    # Store column mappings in session state for later use
    st.session_state.date_col = date_col
    st.session_state.ship_col = ship_col
    st.session_state.inv_col = inv_col
    st.session_state.sales_col = sales_col
    st.session_state.pred_col = pred_col
else:
    date_col = default_columns['date']
    ship_col = default_columns['shipment']
    inv_col = default_columns['inventory']
    sales_col = default_columns['sales']
    pred_col = default_columns['prediction']

# Primary key configuration
primary_keys = st.sidebar.multiselect(
    "Primary Key Columns",
    options=df.columns.tolist(),
    default=['reporter_country_code', 'reporterhq_id', 'product_number'] if all(key in df.columns for key in ['reporter_country_code', 'reporterhq_id', 'product_number']) else []
)

# Store primary keys in session state
st.session_state.primary_keys = primary_keys

# Simulation parameters
st.sidebar.header("Simulation Parameters")
service_level = st.sidebar.slider(
    "Service Level",
    min_value=0.5,
    max_value=0.99,
    value=0.95,
    step=0.01,
    key="service_level_slider"
)

safety_stock_method = st.sidebar.selectbox(
    "Safety Stock Method",
    options=["z_score", "time_between_orders", "percent_of_cycle"],
    index=0,
    key="safety_stock_method_selectbox"
)

order_quantity_method = st.sidebar.selectbox(
    "Order Quantity Method",
    options=["fixed", "economic_order_quantity"],
    index=0,
    key="order_quantity_method_selectbox"
)

periods = st.sidebar.slider(
    "Periods for Order Quantity",
    min_value=1,
    max_value=12,
    value=4,
    step=1,
    key="periods_slider"
)

# Add lead time option
use_lead_time = st.sidebar.checkbox(
    "Use Lead Time in Calculations",
    value=True,
    help="When enabled, lead time will be used in inventory calculations. Disable to ignore lead time."
)

strategies = st.sidebar.multiselect(
    "Strategies to Simulate",
    options=["simple", "reorder_point", "min_max"],
    default=["simple"],
    key="strategies_multiselect"
)

# Action buttons
st.header("Supply Chain Optimization")
col1, col2, col3 = st.columns([1, 1, 10])
with col1:
    run_simulation_button = st.button("Run Simulation", key="run_simulation_button")
with col2:
    run_optimization_button = st.button("Run Optimization")

# Main content area
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data Explorer", 
    "Simulation Results", 
    "Optimization Results",
    "Visualization",
    "Methodology"
])

# Tab 1: Data Explorer
with tab1:
    st.header("Data Explorer")
    
    # Add primary key filter
    if 'df' in locals() and df is not None and primary_keys:
        # Display data summary
        display_data_summary(df, date_col)
        
        # Create a unique identifier for each primary key combination
        df['primary_key_display'] = df.apply(lambda x: ' - '.join([str(x[col]) for col in primary_keys]), axis=1)
        
        # Get unique primary keys
        unique_primary_keys = df['primary_key_display'].unique().tolist()
        
        # Add filter for primary key
        selected_primary_key = st.selectbox(
            "Filter by Primary Key",
            options=["All"] + unique_primary_keys,
            index=1 if unique_primary_keys else 0,  # Select first primary key if available
            key="primary_key_filter"
        )
        
        # Filter data if a specific primary key is selected
        filtered_df = df
        if selected_primary_key != "All":
            filtered_df = df[df['primary_key_display'] == selected_primary_key]
            
            # Filter to latest cutoff if available
            if 'cutoff' in filtered_df.columns:
                latest_cutoff = filtered_df['cutoff'].max()
                filtered_df = filtered_df[filtered_df['cutoff'] == latest_cutoff]
        
        # Display time series data
        display_time_series_tabs(filtered_df, date_col, ship_col, inv_col, sales_col)
        
        # Add Data Export at the end of the page
        st.header("Data Export")
        st.write("Download the complete dataset as Excel file:")
        download_excel_button(filtered_df, "supply_chain_data.xlsx", key="data_explorer_export")
    else:
        st.info("No data available. Please upload a CSV file or use sample data.")

# Run simulation if button is clicked
if run_simulation_button or st.session_state.simulation_run:
    # Initialize optimizer
    optimizer = initialize_optimizer(
        df=df,
        primary_keys=primary_keys,
        date_col=date_col,
        ship_col=ship_col,
        inv_col=inv_col,
        sales_col=sales_col,
        pred_col=pred_col
    )
    
    # Run optimization policies first (required for simulation)
    optimizer = run_optimization(
        optimizer=optimizer,
        service_level=service_level,
        safety_stock_method=safety_stock_method,
        order_quantity_method=order_quantity_method,
        periods=periods,
        use_lead_time=use_lead_time
    )
    
    # Run simulations
    comparison_results, simulation_data = run_simulations(
        optimizer=optimizer,
        strategies=strategies,
        service_level=service_level,
        method=safety_stock_method,
        order_quantity_method=order_quantity_method,
        periods=periods,
        use_lead_time=use_lead_time
    )
    
    # Store in session state
    st.session_state.optimizer = optimizer
    st.session_state.comparison_results = comparison_results
    st.session_state.simulation_data = simulation_data
    st.session_state.simulation_run = True
    
    # Display in Simulation Results tab
    with tab2:
        st.success("Simulation completed successfully!")
        st.markdown("""
        ### Simulation Results
        
        The simulation shows how different inventory strategies would have performed in the past.
        Each product is tested with multiple cutoff dates to evaluate strategy performance across different time periods.
        """)
        
        # Display strategy comparison
        st.subheader("Strategy Comparison")
        display_simulation_results(comparison_results)
        download_excel_button(comparison_results, "strategy_comparison.xlsx", key="comparison_download")
        
        # Add order accuracy analysis section
        st.subheader("Strategy Summary")
        
        # Check if order accuracy metrics are available
        if 'avg_order_diff' in comparison_results.columns:
            # Create a filtered view for order accuracy metrics
            order_metrics = comparison_results[['strategy', 'total_shipments', 'avg_inventory', 
                                              'stockout_instances', 'inventory_turnover', 
                                              'total_orders']].copy()
            
            # Filter out the latest cutoff if cutoff column exists
            if 'cutoff' in comparison_results.columns:
                latest_cutoff = comparison_results['cutoff'].max()
                order_metrics = order_metrics[comparison_results['cutoff'] != latest_cutoff]
            
            # Group by strategy to get average metrics
            order_summary = order_metrics.groupby('strategy').agg({
                'total_shipments': 'sum',
                'avg_inventory': 'mean',
                'stockout_instances': 'sum',
                'inventory_turnover': 'mean',
                'total_orders': 'sum'
            }).reset_index()
            
            # Format the metrics for display
            # Round all numeric columns to 2 decimal places
            numeric_cols = order_summary.select_dtypes(include=['float64', 'float32']).columns
            for col in numeric_cols:
                order_summary[col] = order_summary[col].round(2)
                
            # Format specific columns
            order_summary['total_shipments'] = order_summary['total_shipments'].astype(int)
            order_summary['stockout_instances'] = order_summary['stockout_instances'].astype(int)
            order_summary['total_orders'] = order_summary['total_orders'].astype(int)
            
            # Rename columns for better display
            order_summary = order_summary.rename(columns={
                'total_shipments': 'Total Shipments',
                'avg_inventory': 'Average Inventory',
                'stockout_instances': 'Stockout Instances',
                'inventory_turnover': 'Inventory Turnover',
                'total_orders': 'Total Orders'
            })
            
            # Sort by strategy alphabetically
            order_summary = order_summary.sort_values('strategy').reset_index(drop=True)
            
            # Display the order accuracy metrics
            st.dataframe(order_summary, use_container_width=True)
            
            # Add explanation
            st.info("""
            **Metrics Explanation:**
            - **Total Shipments**: Total quantity of products shipped or ordered (for strategies other than 'actual', this represents proposed orders)
            - **Average Inventory**: Average inventory level maintained across all products and cutoffs
            - **Stockout Instances**: Total number of times inventory fell below zero
            - **Inventory Turnover**: Ratio of sales to average inventory (higher is better)
            - **Total Orders**: Total number of replenishment orders placed
            """)
        else:
            st.info("Order accuracy metrics are not available. These metrics compare proposed orders to actual shipments.")
        
        # Download button for comparison results
        download_excel_button(
            comparison_results,
            filename="strategy_comparison.xlsx",
            key="download_comparison"
        )
        
        # Display simulation details
        st.subheader("Simulation Details")
        st.write("Raw simulation results used to create the comparison:")
        download_excel_button(simulation_data, "simulation_details.xlsx", key="simulation_details_download")
else:
    with tab2:
        st.info("Click 'Run Simulation' above to evaluate different inventory strategies.")

# Run optimization if button is clicked and simulation has been run
if run_optimization_button and st.session_state.simulation_run:
    # Get optimizer from session state
    optimizer = st.session_state.optimizer
    
    # Filter for latest cutoff date
    latest_cutoff = get_latest_cutoff(df, 'cutoff')
    
    if latest_cutoff is not None:
        st.session_state.latest_cutoff = latest_cutoff
        
        # Filter optimizer data for latest cutoff
        latest_data = filter_for_latest_cutoff(optimizer.df, 'cutoff')
        optimizer.df = latest_data
        
        # Re-run optimization for latest data
        optimizer = run_optimization(
            optimizer=optimizer,
            service_level=service_level,
            safety_stock_method=safety_stock_method,
            order_quantity_method=order_quantity_method,
            periods=periods,
            use_lead_time=use_lead_time
        )
        
        # Store in session state
        st.session_state.optimizer = optimizer
        st.session_state.optimization_run = True
        
        # Display in Optimization Results tab
        with tab3:
            st.success(f"Optimization completed successfully for latest cutoff date: {latest_cutoff}")
            st.markdown("""
            ### Optimization Results for Latest Cutoff
            
            These are the optimized inventory policies based on the latest cutoff date.
            These policies can be used for future inventory planning.
            """)
            display_policy_results(optimizer)
    else:
        with tab3:
            st.error("No cutoff dates found in the data")
elif not st.session_state.simulation_run and run_optimization_button:
    with tab3:
        st.warning("Please run simulation first before running optimization.")
elif st.session_state.optimization_run:
    with tab3:
        latest_cutoff = st.session_state.latest_cutoff
        st.success(f"Optimization results available for latest cutoff date: {latest_cutoff}")
        st.markdown("""
        ### Optimization Results for Latest Cutoff
        
        These are the optimized inventory policies based on the latest cutoff date.
        These policies can be used for future inventory planning.
        """)
        display_policy_results(st.session_state.optimizer)
        
        # Add optimized policies download
        st.subheader("Download Optimized Policies")
        st.write("Download the complete set of optimized inventory policies:")
        
        # Get policy results if available
        if hasattr(st.session_state.optimizer, 'policy_df') and st.session_state.optimizer.policy_df is not None:
            policy_df = st.session_state.optimizer.policy_df.copy()
            download_excel_button(policy_df, "optimized_policies.xlsx", key="latest_policies_download")
else:
    with tab3:
        st.info("Click 'Run Optimization' above after running simulation.")

# Visualization tab
with tab4:
    if st.session_state.optimization_run:
        # Get the optimizer from session state
        optimizer = st.session_state.optimizer
        
        # Display projected inventory
        st.header("Projected Inventory")
        st.markdown("""
        This table shows the projected inventory levels for each product based on the optimization results.
        It includes the calculated safety stock, reorder point, and order quantity for each product.
        """)
        
        # Display the projected inventory table
        display_projected_inventory(optimizer)
    elif st.session_state.simulation_run:
        st.info("Run optimization first to see visualization results.")
    else:
        st.info("Run simulation and optimization to see visualization results.")

# Methodology tab
with tab5:
    st.header("Methodology")
    st.markdown("""
    This app uses a combination of simulation and optimization techniques to evaluate different inventory strategies.
    The simulation involves testing each strategy with multiple cutoff dates to evaluate performance across different time periods.
    The optimization applies the best strategy to the latest data for future planning.
    """)
    
    # Inventory Policies section
    st.subheader("Inventory Policies")
    
    # Safety Stock
    st.markdown("""
    #### Safety Stock
    Safety stock is extra inventory maintained to mitigate the risk of stockouts due to uncertainties in demand and supply.
    
    **Calculation Methods:**
    
    1. **Z-Score Method** (Default)
       - Formula: `Safety Stock = Z × σ`
       - Where:
         - Z = Z-score corresponding to desired service level (e.g., 1.645 for 95% service level)
         - σ = Standard deviation of demand during the 13-week moving average period
    
    2. **Demand Variability Method** (When lead time is used)
       - Formula: `Safety Stock = Z × √(L × σ_d² + d² × σ_L²)`
       - Where:
         - Z = Z-score for desired service level
         - L = Average lead time
         - σ_d = Standard deviation of demand
         - d = Average demand
         - σ_L = Standard deviation of lead time
    """)
    
    # Reorder Point
    st.markdown("""
    #### Reorder Point
    The inventory level at which a new order should be placed.
    
    **Calculation:**
    
    - **Without Lead Time**: `Reorder Point = Safety Stock`
    - **With Lead Time**: `Reorder Point = (Average Demand × Lead Time) + Safety Stock`
    
    The average demand is calculated using a 13-week moving average of historical sales data, making it more responsive to recent trends.
    """)
    
    # Order Quantity
    st.markdown("""
    #### Order Quantity
    The amount to order when inventory reaches the reorder point.
    
    **Calculation Methods:**
    
    1. **Fixed Method** (Default)
       - Formula: `Order Quantity = Average Demand × Number of Periods`
       - Where Number of Periods is configurable (default: 4)
    
    2. **Simple Method** (When lead time is used)
       - Formula: `Order Quantity = Average Demand × Lead Time`
    """)
    
    # Inventory Strategies section
    st.subheader("Inventory Strategies")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### Simple Strategy
        
        The Simple strategy orders a fixed quantity when inventory falls below the reorder point.
        
        **Algorithm:**
        ```python
        if inventory <= reorder_point:
            order_quantity = fixed_order_quantity
        else:
            order_quantity = 0
        ```
        
        #### Reorder Point Strategy
        
        The Reorder Point strategy orders up to a target level (reorder point + order quantity) when inventory falls below the reorder point.
        
        **Algorithm:**
        ```python
        if inventory <= reorder_point:
            order_quantity = reorder_point + fixed_order_quantity - inventory
        else:
            order_quantity = 0
        ```
        """)
    
    with col2:
        st.markdown("""
        #### Min-Max Strategy
        
        The Min-Max strategy orders up to a maximum level when inventory falls below a minimum level (safety stock).
        
        **Algorithm:**
        ```python
        if inventory <= safety_stock:
            order_quantity = safety_stock + fixed_order_quantity - inventory
        else:
            order_quantity = 0
        ```
        
        #### Actual Shipments (Baseline)
        
        This is not a strategy but represents the actual shipments that occurred historically. It's used as a baseline for comparison.
        """)
    
    # KPI Calculations section
    st.subheader("KPI Calculations")
    
    st.markdown("""
    #### Service Level
    The percentage of demand that can be satisfied from available inventory.
    
    **Formula:** `Service Level = min(1, Inventory / Actual Sales)`
    
    If actual sales are zero, service level is considered 100%.
    
    #### Inventory Turnover
    A measure of how efficiently inventory is being used to generate sales.
    
    **Formula:** `Inventory Turnover = Actual Sales / Average Inventory`
    
    Higher values indicate more efficient inventory usage.
    
    #### Stockout Instances
    The number of times inventory was insufficient to meet demand.
    
    **Conditions for Stockout:**
    - Inventory ≤ 0, OR
    - Inventory < Actual Sales
    
    #### Inventory Efficiency
    Ratio of total actual sales to average inventory.
    
    **Formula:** `Inventory Efficiency = Total Actual Sales / Average Inventory`
    
    #### Order Efficiency
    Ratio of total actual sales to total shipments.
    
    **Formula:** `Order Efficiency = Total Actual Sales / Total Shipments`
    """)

# Footer
st.markdown("---")
st.markdown("Supply Chain Optimization Dashboard | Created with Streamlit")
