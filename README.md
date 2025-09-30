# Supply Chain Optimizer

A Python library for optimizing inventory management policies with interactive dashboard and comprehensive performance analysis.

## What It Does

- **Optimizes Inventory Policies**: Calculate safety stock, reorder points, and order quantities
- **Compares Strategies**: Test Simple, Reorder Point, and Min-Max inventory strategies
- **Analyzes Performance**: Service levels, inventory turnover, stockout analysis, and order accuracy
- **Interactive Dashboard**: Streamlit web interface for data exploration and visualization
- **Backtesting**: Evaluate strategies across multiple historical periods

## Key Features

- **Three Inventory Strategies** with different ordering logic
- **Safety Stock Calculation** using z-score or demand variability methods
- **Lead Time Support** for realistic inventory optimization
- **Multiple Data Sources**: Sample data, CSV uploads, or database connections
- **Comprehensive Metrics**: Service level, efficiency, and order accuracy analysis
- **Export Results**: Download analysis as Excel files

## Installation

```bash
pip install -r requirements.txt
```

**Key Dependencies**: pandas, numpy, scipy, streamlit, plotly

## Quick Start

### 1. Interactive Dashboard (Recommended)
```bash
streamlit run src/app.py
```
- Upload CSV data or use sample data
- Configure parameters and run simulations
- Compare strategies with interactive visualizations
- Export results to Excel

### 2. Python API
```python
from utils.optimizer import Optimizer
from utils.utils import generate_sample_data

# Generate sample data
df = generate_sample_data(num_products=3, num_cutoffs=4)

# Initialize optimizer
optimizer = Optimizer(
    df=df,
    primary_keys=['reporter_country_code', 'reporterhq_id', 'product_number'],
    date_col='date',
    ship_col='shipment',
    inv_col='inventory',
    sales_col='sales',
    pred_col='prediction'
)

# Run simulations
for strategy in ['simple', 'reorder_point', 'min_max']:
    optimizer.run_simulation(strategy=strategy, service_level=0.95)

# Compare results
summary = optimizer.get_summary_results()
print(summary)
```

### 3. Your Own Data
Required columns: `date`, `shipment`, `inventory`, `sales`, `prediction`, `cutoff`, `sample`
```python
data = pd.read_csv('your_data.csv')
optimizer = Optimizer(df=data, primary_keys=['product_id'], ...)
```

## Inventory Strategies

### Simple Strategy
Orders fixed quantity when inventory ≤ reorder point
- **Best for**: Stable demand, high service level requirements
- **Logic**: `order = fixed_quantity if inventory <= reorder_point else 0`

### Reorder Point Strategy  
Orders up to target level when inventory ≤ reorder point
- **Best for**: Variable demand, significant order costs
- **Logic**: `order = (reorder_point + fixed_quantity - inventory) if inventory <= reorder_point else 0`

### Min-Max Strategy
Orders up to maximum when inventory ≤ minimum (safety stock)
- **Best for**: Seasonal demand, space constraints
- **Logic**: `order = (safety_stock + fixed_quantity - inventory) if inventory <= safety_stock else 0`

## Performance Metrics

### Key Indicators
- **Service Level**: % of demand fulfilled from inventory
- **Inventory Turnover**: Sales / average inventory (efficiency)
- **Stockout Instances**: Times when inventory couldn't meet demand
- **Order Accuracy**: Difference between proposed vs actual orders

### Evaluation Method
- **Backtesting**: Test strategies across multiple historical cutoff dates
- **Train/Test Split**: Calculate policies on training data, evaluate on test periods
- **Fair Comparison**: All strategies tested on identical periods
- **Statistical Analysis**: Results aggregated across cutoffs for robustness

## Data Requirements

```python
# Required columns in your data
- date: datetime, time periods
- primary_keys: columns identifying each product (e.g., product_id, location)
- shipment: numeric, historical shipment quantities  
- inventory: numeric, inventory levels
- sales: numeric, actual sales/demand
- prediction: numeric, forecasted demand
- cutoff: datetime, cutoff dates for train/test splits
- sample: string, 'train' or 'test'
- lead_time: numeric, optional lead time in periods
```

## Safety Stock Methods

### Z-Score Method (Default)
`safety_stock = z_score * std_deviation_of_demand`
- Uses statistical z-scores for service levels (e.g., 1.645 for 95%)
- Best for stable demand patterns

### Demand Variability Method
`safety_stock = z_score * sqrt(L * σ²_demand + D² * σ²_lead_time)`
- Incorporates demand and lead time variability
- Best for variable environments with lead time data

### Project Structure
```
├── src/app.py              # Streamlit dashboard
├── utils/optimizer.py      # Core optimization engine
├── utils/utils.py          # Data generation utilities
├── notebooks/              # Example notebooks
└── data/                   # Sample datasets
```

### Advanced Usage
```python
# Custom parameters
optimizer.run_simulation(
    strategy='min_max',
    service_level=0.99,
    method='demand_variability',
    lead_time_col='lead_time'
)

# Integrate with forecasting
data = pd.merge(supply_data, forecast_data, on=['date', 'product'])
optimizer = Optimizer(df=data, ...)
```

---

**Supply Chain Optimizer** - Data-driven inventory management optimization