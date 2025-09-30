# Supply Chain Optimizer

A robust, high-performance Python library for optimizing inventory management policies and simulating supply chain strategies with order accuracy evaluation.

## Project Structure

- **utils/optimizer.py**: Contains the Optimizer class for inventory management and supply chain optimization
- **utils/utils.py**: Utilities for generating sample data and other helper functions
- **utils/config.py**: Configuration for database connections and data retrieval
- **utils/app_utils.py**: Utility functions for the Streamlit dashboard
- **notebooks/emea_forecaster.ipynb**: Notebook for generating forecasts using the external Forecaster package
- **notebooks/emea_optimization.ipynb**: Notebook for running optimization logic using the Optimizer class
- **notebooks/optim_example.ipynb**: Interactive notebook demonstrating the optimization workflow
- **src/**: Contains example scripts and utilities
  - **src/optim_example.py**: End-to-end example of optimization workflow
  - **src/app.py**: Streamlit dashboard for interactive optimization

## Features

- **Safety Stock Calculation**: Multiple methodologies including z-score and demand variability approaches
- **Reorder Point Determination**: Smart calculation of when to place orders using 13-week moving averages
- **Order Quantity Optimization**: Fixed and dynamic order quantity strategies
- **Strategy Simulation**: Test inventory policies before implementation
- **Performance Evaluation**: Comprehensive metrics to compare strategies
- **Strategy Summary**: Compare proposed orders against actual shipments
- **High Performance**: Optimized for large datasets with progress indicators
- **Lead Time Support**: Realistic inventory optimization accounting for order lead times

## Key Metrics

- **Service Level**: How well inventory meets demand
- **Inventory Efficiency**: Ratio of sales to average inventory
- **Order Efficiency**: Ratio of sales to total shipments
- **Order Accuracy Metrics**:
  - **Average Order Size**: Average quantity ordered by each strategy
  - **Average Order Difference**: Absolute difference between proposed and actual orders
  - **Average % Difference**: Percentage difference relative to actual shipments

## Requirements

- Python 3.7+
- pandas
- NumPy
- SciPy
- PySpark (for database connections and large dataset processing)
- Streamlit (for interactive dashboard)
- Plotly (for interactive visualizations)

## Quick Start

```python
from utils.optimizer import Optimizer
import pandas as pd

# Load your supply chain data
data = pd.read_csv('your_supply_chain_data.csv')

# Initialize the optimizer
optimizer = Optimizer(
    df=data,
    primary_keys=['country', 'distributor', 'product'],
    date_col='date',
    ship_col='supply',
    inv_col='inventory',
    sales_col='sell_in',
    pred_col='prediction'
)

# Run simulations for different strategies
optimizer.run_simulation(strategy='simple')
optimizer.run_simulation(strategy='reorder_point')
optimizer.run_simulation(strategy='min_max')

# Compare strategies (including actual shipments as baseline)
comparison = optimizer.compare_strategies(
    strategies=['simple', 'reorder_point', 'min_max']
)

# View comparison results
print(comparison)

# Save results to Excel
comparison.to_excel('strategy_comparison.xlsx', index=False)
```

## Interactive Dashboard

The project includes a Streamlit dashboard for interactive exploration and optimization:

```bash
cd src
streamlit run app.py
```

The dashboard provides:
- Data exploration and visualization
- Strategy simulation and comparison
- Strategy summary with metrics rounded to 2 decimal places
- Optimization of inventory policies
- Visualization of projected inventory levels
- Convenient action buttons for running simulations and optimizations

## Strategies

The Optimizer supports multiple inventory management strategies:

### Simple Strategy

The simple strategy focuses on maintaining safety stock levels above your forecast:

- **Formula**: Order amount = Forecast + Safety Stock - Current Inventory
- Best for products with stable demand patterns
- Prioritizes service level over inventory costs

### Reorder Point Strategy

The reorder point strategy uses reorder points and fixed order quantities:

- **Formula**: When inventory falls below reorder point, order a fixed quantity
- Better for products with variable demand or when order costs are significant
- Balances service levels with inventory carrying costs

### Min-Max Strategy

The min-max strategy maintains inventory between minimum and maximum levels:

- **Formula**: When inventory falls below minimum, order up to maximum level
- Good for products with seasonal demand patterns
- Provides flexibility while controlling inventory costs

## Performance Metrics

The simulation provides several key performance indicators:

- **Total Shipments**: Sum of orders placed
- **Average Inventory**: Mean inventory level maintained
- **Stockout Instances**: Number of times demand exceeds inventory
- **Inventory Turnover**: Sales to average inventory ratio
- **Total Orders**: Sum of orders placed
- **Average Order Difference**: Mean absolute difference between proposed and actual orders
- **Average Order Difference %**: Mean percentage difference relative to actual shipments
- **Average Service Level**: Percentage of demand fulfilled
- **Total Sales**: Sum of predicted sales in test period

## Implementation Details

### Forecaster Integration

The project uses an external package named Forecaster for generating time series predictions. The forecasting process is demonstrated in the `emea_forecaster.ipynb` notebook, which:

1. Loads and preprocesses supply chain data
2. Applies the Forecaster package to generate predictions
3. Outputs forecast data that can be used by the Optimizer

### Safety Stock Methods

1. **Z-Score Method**: Safety Stock = Z × σ
   - Z = Z-score for desired service level (e.g., 1.645 for 95%)
   - σ = Standard deviation of historical demand

2. **Demand Variability Method**: Safety Stock = Z × √(L × σ²ᴅ + D² × σ²ʟ)
   - L = Average lead time
   - D = Average demand
   - σᴅ = Standard deviation of demand
   - σʟ = Standard deviation of lead time

### Moving Average for Mean Sales

The optimizer uses a 13-week moving average for calculating mean sales, making the inventory optimization more responsive to recent trends rather than using a simple mean of all historical data.

### Progress Indicators

The optimizer includes progress indicators that show:
- Percentage of cutoffs processed during simulation
- Number of cutoffs processed out of total
- Percentage of groups processed during order creation
- Number of groups processed out of total

## Advanced Usage

### Customizing Simulation Parameters

```python
# Run simulation with custom parameters
optimizer.run_simulation(
    cutoff_col='cutoff',
    strategy='min_max',
    min_order=100,  # Minimum order quantity
    max_order=5000,  # Maximum order quantity
    lead_time=2     # Lead time in weeks
)

# Evaluate the simulation
metrics = optimizer.evaluate_simulation(cutoff_col='cutoff')
```

### Combining with Forecast Models

The Optimizer works well with various forecasting models:

```python
# Assuming 'forecast_data' contains your predictions
data = pd.merge(
    supply_chain_data,
    forecast_data[['date', 'product', 'forecast']],
    on=['date', 'product']
)

# Initialize optimizer with combined data
optimizer = Optimizer(df=data, ...)