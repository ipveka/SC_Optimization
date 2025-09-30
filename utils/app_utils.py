"""
Utility functions for the Supply Chain Optimization Streamlit app.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import streamlit as st
import io
import os
from utils.optimizer import Optimizer
from utils.utils import generate_sample_data, load_csv_data
from utils.config import DATABASE, DEFAULT_TABLE, get_table_name, get_data
import copy

def load_sample_data(num_products=3, num_cutoffs=3, cutoff_frequency='yearly', use_cached=True):
    """
    Load or generate sample data for the app.
    
    Args:
        num_products (int): Number of products to generate
        num_cutoffs (int): Number of cutoff dates to generate
        cutoff_frequency (str): Frequency for generating cutoff dates
        use_cached (bool): Whether to use cached data if available
        
    Returns:
        pd.DataFrame: Sample data
    """
    # Create cache key based on parameters
    cache_key = f"sample_data_{num_products}_{num_cutoffs}_{cutoff_frequency}"
    
    # Check if data is already in session state with the same parameters
    if use_cached and cache_key in st.session_state:
        return st.session_state[cache_key]
    
    # Generate new sample data
    df = generate_sample_data(
        start_date="2022-01-01",
        end_date="2025-12-31",
        reporter_country_code="FR",
        reporterhq_id=12345,
        num_products=num_products,
        num_cutoffs=num_cutoffs,
        cutoff_frequency=cutoff_frequency
    )
    
    # Cache in session state
    st.session_state[cache_key] = df
    
    return df

def load_uploaded_data(uploaded_file, date_col='date', cutoff_col='cutoff'):
    """
    Load data from an uploaded CSV file.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        date_col (str): Name of the date column
        cutoff_col (str): Name of the cutoff column
        
    Returns:
        pd.DataFrame: Loaded data or None if loading failed
    """
    try:
        # Read the CSV file
        df = pd.read_csv(uploaded_file)
        
        # Convert date columns to datetime
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])
        
        if cutoff_col in df.columns:
            df[cutoff_col] = pd.to_datetime(df[cutoff_col])
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def validate_uploaded_data(df, required_columns):
    """
    Validate that the uploaded data contains the required columns.
    
    Args:
        df (pd.DataFrame): DataFrame to validate
        required_columns (list): List of required column names
        
    Returns:
        bool: True if valid, False otherwise
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        st.error(f"Missing required columns: {', '.join(missing_columns)}")
        return False
    
    return True

def initialize_optimizer(df, primary_keys, date_col, ship_col, inv_col, sales_col, pred_col):
    """
    Initialize the Optimizer with the given data and parameters.
    
    Args:
        df (pd.DataFrame): Data to optimize
        primary_keys (list): List of primary key columns
        date_col (str): Date column name
        ship_col (str): Shipment column name
        inv_col (str): Inventory column name
        sales_col (str): Sales column name
        pred_col (str): Prediction column name
        
    Returns:
        Optimizer: Initialized optimizer
    """
    # Create optimizer
    optimizer = Optimizer(
        df=df,
        primary_keys=primary_keys,
        date_col=date_col,
        ship_col=ship_col,
        inv_col=inv_col,
        sales_col=sales_col,
        pred_col=pred_col
    )
    
    return optimizer

def run_optimization(optimizer, service_level, safety_stock_method, order_quantity_method, periods, use_lead_time=True):
    """
    Run inventory policies optimization.
    
    Args:
        optimizer (Optimizer): Initialized optimizer
        service_level (float): Service level for safety stock
        safety_stock_method (str): Method for safety stock calculation
        order_quantity_method (str): Method for order quantity calculation
        periods (int): Number of periods for fixed order quantity
        use_lead_time (bool): Whether to use lead time in calculations
        
    Returns:
        Optimizer: Optimizer with policies calculated
    """
    optimizer.run_policies(
        service_level=service_level,
        method=safety_stock_method,
        lead_time_col='lead_time' if use_lead_time else None,
        order_quantity_method=order_quantity_method,
        periods=periods
    )
    
    return optimizer

def run_simulations(optimizer, strategies, service_level=0.95, method='z_score', order_quantity_method='fixed', periods=4, use_lead_time=True):
    """
    Run simulations for different strategies.
    
    Args:
        optimizer (Optimizer): Optimizer instance
        strategies (list): List of strategies to simulate
        service_level (float): Service level for safety stock calculation
        method (str): Method for safety stock calculation
        order_quantity_method (str): Method for order quantity calculation
        periods (int): Number of periods for order quantity calculation
        use_lead_time (bool): Whether to use lead time in calculations
        
    Returns:
        tuple: (comparison_results, simulation_data)
            - comparison_results: DataFrame with strategy comparison metrics
            - simulation_data: DataFrame with raw simulation data
    """
    # Make a copy of the optimizer to avoid modifying the original
    sim_optimizer = copy.deepcopy(optimizer)
    
    # Run simulations for each strategy
    for strategy in strategies:
        sim_optimizer.run_simulation(
            strategy=strategy,
            service_level=service_level,
            method=method,
            order_quantity_method=order_quantity_method,
            periods=periods,
            lead_time_col='lead_time' if use_lead_time else None
        )
    
    # Compare strategies without re-running simulations
    comparison = sim_optimizer.compare_strategies(
        strategies=strategies,
        skip_simulation=True  # Skip re-running simulations
    )
    
    # Return both the comparison results and the raw simulation data
    return comparison, sim_optimizer.df

def get_latest_cutoff(df, cutoff_col='cutoff'):
    """
    Get the latest cutoff date from the data.
    
    Args:
        df (pd.DataFrame): DataFrame with cutoff dates
        cutoff_col (str): Name of the cutoff column
        
    Returns:
        str or pd.Timestamp: Latest cutoff date
    """
    if df.empty:
        return None
    
    latest_cutoff = df[cutoff_col].max()
    return latest_cutoff

def filter_for_latest_cutoff(df, cutoff_col='cutoff'):
    """
    Filter the data for the latest cutoff date.
    
    Args:
        df (pd.DataFrame): DataFrame to filter
        cutoff_col (str): Name of the cutoff column
        
    Returns:
        pd.DataFrame: Filtered DataFrame
    """
    latest_cutoff = get_latest_cutoff(df, cutoff_col)
    if latest_cutoff is None:
        return df
    
    return df[df[cutoff_col] == latest_cutoff].copy()

def plot_time_series(df, date_col, value_col, color_col=None, title=None):
    """
    Create a plotly figure of a time series.
    
    Args:
        df (pd.DataFrame): DataFrame with time series data
        date_col (str): Date column name
        value_col (str): Value column name
        color_col (str, optional): Column to use for color grouping
        title (str, optional): Plot title
        
    Returns:
        go.Figure: Plotly figure with time series
    """
    if df.empty:
        return None
    
    if title is None:
        title = f'{value_col} Over Time'
    
    if color_col:
        fig = px.line(
            df,
            x=date_col,
            y=value_col,
            color=color_col,
            title=title,
            labels={
                date_col: 'Date',
                value_col: value_col.replace('_', ' ').title(),
                color_col: color_col.replace('_', ' ').title()
            }
        )
    else:
        fig = px.line(
            df,
            x=date_col,
            y=value_col,
            title=title,
            labels={
                date_col: 'Date',
                value_col: value_col.replace('_', ' ').title()
            }
        )
    
    # Update layout
    fig.update_layout(
        xaxis_title='Date',
        yaxis_title=value_col.replace('_', ' ').title(),
        hovermode='x unified'
    )
    
    return fig

def plot_inventory_levels(optimizer, product_key, cutoff_date, strategies, date_col, inv_col):
    """
    Create a plotly figure of inventory levels for a specific product and cutoff.
    
    Args:
        optimizer (Optimizer): Optimizer with simulation results
        product_key (str): Primary key of the product to visualize
        cutoff_date (str or pd.Timestamp): Cutoff date to visualize
        strategies (list): List of strategies to include
        date_col (str): Date column name
        inv_col (str): Inventory column name
        
    Returns:
        go.Figure: Plotly figure with inventory levels
    """
    # Filter data for the specific product and cutoff
    product_results = optimizer.df[
        (optimizer.df['primary_key'] == product_key) & 
        (optimizer.df['cutoff'] == cutoff_date)
    ]
    
    # Filter for test data only
    test_results = product_results[product_results['sample'] == 'test']
    
    if test_results.empty:
        return None
    
    # Create figure
    fig = go.Figure()
    
    # Add inventory levels for each strategy
    for strategy in strategies:
        strategy_col = f'inventory_{strategy}'
        if strategy_col in test_results.columns:
            fig.add_trace(go.Scatter(
                x=test_results[date_col],
                y=test_results[strategy_col],
                mode='lines',
                name=f'{strategy.capitalize()} Strategy'
            ))
        elif f'{inv_col}_{strategy}' in test_results.columns:
            fig.add_trace(go.Scatter(
                x=test_results[date_col],
                y=test_results[f'{inv_col}_{strategy}'],
                mode='lines',
                name=f'{strategy.capitalize()} Strategy'
            ))
    
    # Add safety stock line
    fig.add_trace(go.Scatter(
        x=test_results[date_col],
        y=test_results['safety_stock'],
        mode='lines',
        line=dict(dash='dash'),
        name='Safety Stock'
    ))
    
    # Add vertical line at cutoff date using add_shape instead of add_vline
    # This avoids type conversion issues with timestamps
    fig.add_shape(
        type="line",
        x0=cutoff_date,
        x1=cutoff_date,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="red", width=2, dash="dash"),
    )
    
    # Add annotation for the cutoff date
    fig.add_annotation(
        x=cutoff_date,
        y=1,
        yref="paper",
        text="Cutoff Date",
        showarrow=False,
        font=dict(color="red"),
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="red",
        borderwidth=1,
        borderpad=4,
    )
    
    # Update layout
    fig.update_layout(
        title=f'Projected Inventory Levels for {product_key} (Cutoff: {cutoff_date})',
        xaxis_title='Date',
        yaxis_title='Units',
        legend_title='Legend',
        hovermode='x unified'
    )
    
    return fig

def plot_strategy_comparison(comparison_results, metric='avg_service_level'):
    """
    Create a plotly figure comparing strategies across different metrics.
    
    Args:
        comparison_results (pd.DataFrame): Results from compare_strategies
        metric (str): Metric to visualize
        
    Returns:
        go.Figure: Plotly figure with strategy comparison
    """
    if comparison_results is None or comparison_results.empty:
        return None
    
    # Create a copy to avoid modifying the original
    df = comparison_results.copy()
    
    # Check if the metric exists
    if metric not in df.columns:
        available_metrics = [col for col in df.columns if col not in ['experiment', 'strategy', 'primary_key', 'cutoff']]
        if not available_metrics:
            return None
        # Use the first available metric
        metric = available_metrics[0]
    
    # Format the metric for better display
    metric_title = format_metric_name(metric)
    
    # Determine if the metric is a percentage
    is_percentage = metric in ['avg_service_level']
    
    # Determine if higher is better for this metric
    higher_is_better = metric in ['avg_service_level', 'inventory_turnover']
    lower_is_better = metric in ['stockout_instances'] 
    
    # Group by strategy to get aggregated metrics for the summary view
    summary_df = df.groupby('strategy').agg({
        metric: 'mean'
    }).reset_index()
    
    # Determine the correct title based on the metric
    if metric.startswith('avg_'):
        title = f'Average {metric_title} by Strategy'
    elif metric.startswith('total_'):
        title = f'Total {metric_title} by Strategy'
    else:
        title = f'{metric_title} by Strategy'
    
    # Create summary bar chart
    fig = px.bar(
        summary_df,
        x='strategy',
        y=metric,
        color='strategy',
        title=title,
        labels={
            metric: metric_title,
            'strategy': 'Strategy'
        }
    )
    
    # Update layout
    fig.update_layout(
        xaxis_title='Strategy',
        legend_title='Strategy',
        hovermode='x unified'
    )
    
    # Add percentage formatting if needed
    if is_percentage:
        fig.update_layout(
            yaxis=dict(
                tickformat='.1%',
                title=f"{metric_title} (%)"
            )
        )
        
    # Add annotations for best/worst strategy
    if not summary_df.empty:
        if higher_is_better:
            best_strategy = summary_results.loc[summary_results[metric].idxmax()]
            fig.add_annotation(
                x=best_strategy['strategy'],
                y=best_strategy[metric],
                text="Best",
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=-40
            )
        elif lower_is_better:
            best_strategy = summary_results.loc[summary_results[metric].idxmin()]
            fig.add_annotation(
                x=best_strategy['strategy'],
                y=best_strategy[metric],
                text="Best",
                showarrow=True,
                arrowhead=1,
                ax=0,
                ay=-40
            )
    
    # Return the figure
    return fig

def format_metric_name(metric):
    """Format metric name for display"""
    return metric.replace('_', ' ').title()

def get_metric_description(metric):
    """Get description for a metric"""
    descriptions = {
        'avg_service_level': 'Percentage of demand fulfilled (higher is better)',
        'avg_inventory': 'Average inventory level maintained (lower is better for cost)',
        'total_sales': 'Sum of predicted sales in test period',
        'total_orders': 'Sum of orders placed during test period',
        'stockout_instances': 'Number of times demand exceeds inventory (lower is better)',
        'inventory_turnover': 'Sales to average inventory ratio (higher is better for efficiency)'
    }
    return descriptions.get(metric, 'No description available')

def display_data_summary(df, date_col='date'):
    """
    Display summary of the data including date range, product count, etc.
    
    Args:
        df (pd.DataFrame): DataFrame with supply chain data
        date_col (str): Column name for date
    """
    st.header("Data Summary")
    
    # Create summary metrics
    metrics = {
        "Total Records": len(df),
        "Products": df['product_number'].nunique() if 'product_number' in df.columns else 0,
        "Date Range": f"{df[date_col].min().strftime('%Y-%m-%d')} to {df[date_col].max().strftime('%Y-%m-%d')}" if date_col in df.columns and not df[date_col].empty else "N/A",
        "Train Records": len(df[df['sample'] == 'train']) if 'sample' in df.columns else 0,
        "Test Records": len(df[df['sample'] == 'test']) if 'sample' in df.columns else 0
    }
    
    # Convert to DataFrame for display
    summary_df = pd.DataFrame({
        "Metric": list(metrics.keys()),
        "Value": list(metrics.values())
    })
    
    # Convert date range to string to avoid serialization issues
    summary_df['Value'] = summary_df['Value'].astype(str)
    
    # Display metrics in a table
    st.table(summary_df)

def display_time_series_tabs(df, date_col, ship_col, inv_col, sales_col, color_col='product_number'):
    """
    Display time series data in tabs.
    
    Args:
        df (pd.DataFrame): DataFrame with time series data
        date_col (str): Date column name
        ship_col (str): Shipment column name
        inv_col (str): Inventory column name
        sales_col (str): Sales column name
        color_col (str): Column to use for color coding
    """
    # Create tabs for different time series
    ts_tab1, ts_tab2, ts_tab3 = st.tabs(["Shipments", "Inventory", "Sales"])
    
    # Check if data is available
    if df is None or df.empty:
        for tab in [ts_tab1, ts_tab2, ts_tab3]:
            with tab:
                st.info("No data available for visualization.")
        return
    
    # Ensure date column is datetime
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    
    # Shipments tab
    with ts_tab1:
        st.subheader("Shipment Time Series")
        if ship_col in df.columns and date_col in df.columns:
            fig = px.line(
                df, 
                x=date_col, 
                y=ship_col, 
                color=color_col if color_col in df.columns else None,
                title=f"Shipments Over Time"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"Missing required columns: {date_col} or {ship_col}")
    
    # Inventory tab
    with ts_tab2:
        st.subheader("Inventory Time Series")
        if inv_col in df.columns and date_col in df.columns:
            fig = px.line(
                df, 
                x=date_col, 
                y=inv_col, 
                color=color_col if color_col in df.columns else None,
                title=f"Inventory Over Time"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"Missing required columns: {date_col} or {inv_col}")
    
    # Sales tab
    with ts_tab3:
        st.subheader("Sales Time Series")
        if sales_col in df.columns and date_col in df.columns:
            fig = px.line(
                df, 
                x=date_col, 
                y=sales_col, 
                color=color_col if color_col in df.columns else None,
                title=f"Sales Over Time"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"Missing required columns: {date_col} or {sales_col}")

def display_policy_results(optimizer):
    """
    Display the results of policy calculations.
    
    Args:
        optimizer (Optimizer): Optimizer with policies calculated
    """
    st.subheader("Inventory Policy Results")
    
    # Get unique policy results
    policy_results = optimizer.df[['primary_key', 'safety_stock', 'reorder_point', 'order_quantity']].drop_duplicates()
    
    # Display as dataframe
    st.dataframe(policy_results.reset_index(drop=True))
    
    # Create a bar chart of safety stock by product
    fig = px.bar(
        policy_results,
        x='primary_key',
        y='safety_stock',
        title='Safety Stock by Product',
        labels={
            'primary_key': 'Product',
            'safety_stock': 'Safety Stock Units'
        }
    )
    
    st.plotly_chart(fig, use_container_width=True)

def display_simulation_results(comparison_results):
    """
    Display the results of strategy simulations.
    
    Args:
        comparison_results (pd.DataFrame): Aggregated results from run_simulations
    """
    if comparison_results is None or comparison_results.empty:
        st.warning("No simulation results available.")
        return
    
    # Filter out the latest cutoff if cutoff column exists
    filtered_results = comparison_results.copy()
    if 'cutoff' in filtered_results.columns:
        latest_cutoff = filtered_results['cutoff'].max()
        filtered_results = filtered_results[filtered_results['cutoff'] != latest_cutoff]
        
        if filtered_results.empty:
            st.warning("No historical data available for simulation after excluding the latest cutoff.")
            return
    
    # Define all the metrics we want to show in a specific order
    metrics_to_show = [
        'total_shipments', 
        'avg_inventory', 
        'stockout_instances', 
        'inventory_turnover', 
        'total_orders', 
        'avg_service_level'
    ]
    
    # Filter metrics to only those that exist in the data
    available_metrics = [m for m in metrics_to_show if m in filtered_results.columns]
    
    # Select metric for visualization
    metric = st.selectbox(
        "Select Metric for Comparison",
        options=available_metrics,
        format_func=format_metric_name
    )
    
    # Display metric description with calculation method
    metric_descriptions = {
        'total_shipments': """
        **Total Shipments**: The total quantity of products shipped or ordered.
        *Calculation*: Sum of all shipments across all cutoff dates for each product.
        For strategies other than 'actual', this represents the proposed orders.
        """,
        'avg_inventory': """
        **Average Inventory**: The average inventory level maintained.
        *Calculation*: Average of inventory levels across all cutoff dates for each product.
        Lower values indicate more efficient inventory management.
        """,
        'total_sales': """
        **Total Sales**: The sum of predicted sales in test period.
        *Calculation*: Sum of all sales across all cutoff dates for each product.
        """,
        'stockout_instances': """
        **Stockout Instances**: The total number of times inventory fell below zero.
        *Calculation*: Sum of all stockout events across all cutoff dates for each product.
        """,
        'inventory_turnover': """
        **Inventory Turnover**: The ratio of sales to average inventory.
        *Calculation*: Average of inventory turnover ratios across all cutoff dates for each product.
        Higher values indicate more efficient inventory management.
        """,
        'total_orders': """
        **Total Orders**: The total number of replenishment orders placed.
        *Calculation*: Sum of all orders placed across all cutoff dates for each product.
        """,
        'avg_service_level': """
        **Average Service Level**: The percentage of demand that was fulfilled.
        *Calculation*: Average of service levels across all cutoff dates for each product.
        Higher values indicate better customer satisfaction.
        """
    }
    st.markdown(metric_descriptions.get(metric, ""))
    
    # Create visualization using the selected metric
    fig = plot_strategy_comparison(filtered_results, metric)
    if fig:
        st.plotly_chart(fig, use_container_width=True)
    
    # Then show the data table with all metrics
    st.subheader("Strategy Comparison Data")
    st.markdown("""
    This table shows the performance metrics for each strategy, aggregated across all cutoff dates (excluding the latest).
    The metrics are calculated at the product level to provide a clear comparison of strategy effectiveness.
    """)
    
    # Format the data for display
    display_df = filtered_results.copy()
    
    # Ensure all required columns are present
    for col in available_metrics:
        if col not in display_df.columns:
            display_df[col] = np.nan
    
    # Reorder columns to match the metrics_to_show order
    columns_to_display = ['strategy', 'primary_key']
    if 'cutoff' in display_df.columns:
        columns_to_display.append('cutoff')
    
    # Add available metrics in the specified order
    columns_to_display.extend([col for col in available_metrics if col in display_df.columns])
    
    # Filter to only include columns that exist in the dataframe
    columns_to_display = [col for col in columns_to_display if col in display_df.columns]
    
    # Reorder the dataframe columns
    display_df = display_df[columns_to_display]
    
    # Sort by strategy alphabetically
    display_df = display_df.sort_values('strategy').reset_index(drop=True)
    
    # Round all numeric columns to 2 decimal places
    numeric_cols = display_df.select_dtypes(include=['float64', 'float32']).columns
    for col in numeric_cols:
        display_df[col] = display_df[col].round(2)
    
    # Format percentage columns
    for col in ['avg_service_level']:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
    
    # Format integer columns
    for col in ['total_shipments', 'stockout_instances', 'total_orders']:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda x: f"{int(x)}" if pd.notnull(x) else "N/A")
    
    # Display the data
    st.dataframe(display_df, use_container_width=True)

def display_projected_inventory(optimizer):
    """
    Display projected inventory levels for each product.
    
    Args:
        optimizer (Optimizer): Optimizer instance with simulation results
    """
    if optimizer is None or not hasattr(optimizer, 'df') or optimizer.df is None:
        st.warning("No optimizer data available.")
        return
    
    # Get the latest cutoff date
    if 'cutoff' in optimizer.df.columns:
        latest_cutoff = optimizer.df['cutoff'].max()
        cutoff_filter = optimizer.df['cutoff'] == latest_cutoff
    else:
        cutoff_filter = pd.Series(True, index=optimizer.df.index)
    
    # Get all primary keys
    primary_keys = optimizer.get_primary_keys()
    
    if not primary_keys:
        st.warning("No primary keys found in the data.")
        return
    
    # Create tabs for different strategies
    strategy_tabs = st.tabs(["Simple", "Reorder Point", "Min-Max"])
    
    for i, strategy in enumerate(['simple', 'reorder_point', 'min_max']):
        with strategy_tabs[i]:
            # Simulate orders using the create_orders function if needed
            strategy_ship_col = f'{optimizer.ship_col}_{strategy}'
            strategy_inv_col = f'{optimizer.inv_col}_{strategy}'
            
            if strategy_ship_col not in optimizer.df.columns or strategy_inv_col not in optimizer.df.columns:
                # Create orders for this strategy
                st.info(f"Simulating {strategy} strategy...")
                sim_df = optimizer.create_orders(optimizer.df, strategy)
            else:
                sim_df = optimizer.df
            
            # Select a product to visualize
            selected_product = st.selectbox(
                "Select Product to Visualize",
                options=primary_keys,
                key=f"product_select_{strategy}"
            )
            
            # Filter data for the selected product and latest cutoff
            product_mask = sim_df['primary_key'] == selected_product
            filtered_data = sim_df[product_mask & cutoff_filter].copy()
            
            if filtered_data.empty:
                st.warning(f"No data available for {selected_product} with {strategy} strategy.")
                continue
            
            # Sort by date
            filtered_data = filtered_data.sort_values(optimizer.date_col)
            
            # Filter for date >= 2024 for the plot
            filtered_data['year'] = pd.to_datetime(filtered_data[optimizer.date_col]).dt.year
            plot_data = filtered_data[filtered_data['year'] >= 2024].copy()
            
            # Create inventory projection plot
            fig = px.line(
                plot_data, 
                x=optimizer.date_col, 
                y=[strategy_inv_col, optimizer.inv_col, 'reorder_point', 'safety_stock'],
                title=f"Projected Inventory for {selected_product} ({strategy} strategy)",
                labels={
                    optimizer.date_col: 'Date',
                    strategy_inv_col: 'Projected Inventory',
                    optimizer.inv_col: 'Actual Inventory',
                    'reorder_point': 'Reorder Point',
                    'safety_stock': 'Safety Stock'
                }
            )
            
            # Update line colors and styles
            fig.update_traces(
                line=dict(width=2),
                selector=dict(name=strategy_inv_col)
            )
            fig.update_traces(
                line=dict(width=2, dash='dot'),
                selector=dict(name=optimizer.inv_col)
            )
            
            # Add shipment markers
            shipment_data = plot_data[plot_data[strategy_ship_col] > 0]
            if not shipment_data.empty:
                fig.add_scatter(
                    x=shipment_data[optimizer.date_col],
                    y=shipment_data[strategy_inv_col],
                    mode='markers',
                    marker=dict(size=10, color='red'),
                    name='Order Placed'
                )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Display data table - only show test data
            st.subheader("Projected Inventory Data")
            
            # Get test data
            test_data = filtered_data[filtered_data['sample'] == 'test'].copy()
            
            # Get the last 3 rows from training data
            train_data = filtered_data[filtered_data['sample'] == 'train'].copy()
            if not train_data.empty:
                train_data = train_data.sort_values(optimizer.date_col).tail(3)
                
                # Combine train and test data
                combined_data = pd.concat([train_data, test_data]).sort_values(optimizer.date_col)
            else:
                combined_data = test_data
            
            if combined_data.empty:
                st.warning("No data available for display.")
            else:
                display_cols = [optimizer.date_col, 'sample', strategy_inv_col, optimizer.inv_col, strategy_ship_col, 
                              optimizer.pred_col, 'safety_stock', 'reorder_point', 'order_quantity']
                
                # Rename columns for display
                display_data = combined_data[display_cols].copy()
                display_data = display_data.rename(columns={
                    strategy_inv_col: 'Projected Inventory',
                    optimizer.inv_col: 'Actual Inventory',
                    strategy_ship_col: 'Order Quantity',
                    optimizer.pred_col: 'Forecast',
                    'safety_stock': 'Safety Stock',
                    'reorder_point': 'Reorder Point',
                    'order_quantity': 'Standard Order Size',
                    'sample': 'Data Type'
                })
                
                # Add visual indicator for train vs test data
                display_data['Data Type'] = display_data['Data Type'].map({'train': '🔍 Training', 'test': '🔮 Test'})
                
                # Reorder columns as requested
                ordered_cols = [optimizer.date_col, 'Data Type', 'Order Quantity', 'Projected Inventory', 
                               'Forecast', 'Safety Stock', 'Reorder Point', 'Standard Order Size']
                
                # Add Actual Inventory column if it exists
                if 'Actual Inventory' in display_data.columns:
                    ordered_cols.insert(3, 'Actual Inventory')
                
                # Ensure all columns exist before reordering
                final_cols = [col for col in ordered_cols if col in display_data.columns]
                display_data = display_data[final_cols]
                
                st.dataframe(display_data.reset_index(drop=True), use_container_width=True)
                
                # Add download button
                download_excel_button(
                    test_data, 
                    f"{selected_product}_{strategy}_projection.xlsx", 
                    key=f"download_{strategy}_{selected_product}"
                )

# Database query functions
def get_available_tables(database=None):
    """
    Get a list of available tables for the database.
    This is a placeholder - in a real application, this would query the database for available tables.
    
    Returns:
        list: List of available table names
    """
    # In a real application, this would query the database metadata
    # For now, we'll return a static list
    return [
        'E2E_Optim_Forecast'
    ]

def query_database(spark, table=None, filter_column=None, filter_value=None):
    """
    Query the database using the simplified configuration from config.py
    
    Args:
        spark: Spark session
        table (str, optional): Table name
        filter_column (str, optional): Column name to filter on
        filter_value (str, optional): Value to filter for
        
    Returns:
        pd.DataFrame: Pandas DataFrame with query results
    """
    try:
        # Use the get_data function from config.py
        spark_df = get_data(spark, table, filter_column, filter_value)
            
        # Convert Spark DataFrame to Pandas DataFrame
        return spark_df.toPandas()
    except Exception as e:
        st.error(f"Error querying database: {str(e)}")
        return None

def display_query_interface():
    """
    Display a Streamlit interface for querying the database
    
    Returns:
        pd.DataFrame or None: Query results as a Pandas DataFrame if query was executed
    """
    st.header("Database Query")
    
    # Table selection
    available_tables = get_available_tables()
    table = st.selectbox(
        "Select Table",
        options=available_tables,
        index=0 if 'E2E_Optim_Forecast' in available_tables else 0
    )
    
    # Filters
    st.subheader("Filters")
    use_filters = st.checkbox("Add filter")
    
    filter_column = None
    filter_value = None
    if use_filters:
        # Add filter fields
        col1, col2 = st.columns(2)
        
        with col1:
            filter_column = st.text_input("Column name")
        
        with col2:
            filter_value = st.text_input("Value")
    
    # Query execution
    execute_query = st.button("Execute Query")
    
    if execute_query:
        # Check if we have spark available
        if 'spark' not in globals() and 'spark' not in locals():
            st.warning("Spark session not available. This is a simulation.")
            
            # Simulate query results for demonstration
            if table == 'E2E_Optim_Forecast':
                # Create sample forecast data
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
                
                st.success(f"Query executed successfully! Returned {len(df)} rows.")
                return df
            else:
                st.info("This is a simulation. No actual data retrieved.")
                return None
        else:
            # Execute actual query using Spark
            result_df = query_database(
                spark,
                table=table,
                filter_column=filter_column if filter_column else None,
                filter_value=filter_value if filter_value else None
            )
            
            if result_df is not None:
                st.success(f"Query executed successfully! Returned {len(result_df)} rows.")
                return result_df
            
    return None

def download_excel_button(df, filename="data.xlsx", key=None):
    """
    Create a download button for a DataFrame as Excel.
    
    Args:
        df (pd.DataFrame): DataFrame to download
        filename (str): Name of the file to download
        key (str, optional): Unique key for the download button
    """
    if df is None or df.empty:
        return
    
    # Create a BytesIO object
    output = io.BytesIO()
    
    # Create Excel writer
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Data')
        
        # Get the xlsxwriter workbook and worksheet objects
        workbook = writer.book
        worksheet = writer.sheets['Data']
        
        # Add some formatting
        header_format = workbook.add_format({
            'bold': True,
            'text_wrap': True,
            'valign': 'top',
            'fg_color': '#D7E4BC',
            'border': 1
        })
        
        # Write the column headers with the defined format
        for col_num, value in enumerate(df.columns.values):
            worksheet.write(0, col_num, value, header_format)
            
        # Auto-adjust columns' width
        for i, col in enumerate(df.columns):
            # Find the maximum length of the data in each column
            max_len = max(
                df[col].astype(str).map(len).max(),  # Length of largest item
                len(str(col))  # Length of column name
            ) + 2  # Adding a little extra space
            
            worksheet.set_column(i, i, max_len)  # Set column width
    
    # Reset pointer to the start
    output.seek(0)
    
    # Generate a unique key if not provided
    if key is None:
        key = f"download_excel_{filename}_{id(df)}"
    
    # Create download button
    st.download_button(
        label=f"Download Excel",
        data=output,
        file_name=filename,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=key
    )
