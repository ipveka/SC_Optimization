"""
Configuration file for E2E Supply Chain Optimization application.
Contains parameters for data sources and simple query functionality.
"""

# Database configuration
DATABASE = 'example_db'
DEFAULT_TABLE = 'forecast_result'

# Function to build the table name
def get_table_name(table=None):
    """
    Build the fully qualified table name
    
    Args:
        table (str, optional): Table name. Defaults to DEFAULT_TABLE.
        
    Returns:
        str: Fully qualified table name
    """
    if table is None:
        table = DEFAULT_TABLE
        
    return f"{DATABASE}.{table}"

# Function to get data using Spark SQL
def get_data(spark, table=None, filter_column=None, filter_value=None):
    """
    Fetch data using Spark SQL with a simple query
    
    Args:
        spark: Spark session
        table (str, optional): Table name to query. Defaults to DEFAULT_TABLE.
        filter_column (str, optional): Column name to filter on
        filter_value (str, optional): Value to filter for
        
    Returns:
        DataFrame: Spark DataFrame with query results
    """
    # Build the table name
    table_name = get_table_name(table)
    
    # Build the query
    query = f"SELECT * FROM {table_name}"
    
    # Add filter if provided
    if filter_column and filter_value is not None:
        # Check if value should be quoted (string) or not (numeric)
        try:
            float(filter_value)  # Test if numeric
            query += f" WHERE {filter_column} = {filter_value}"
        except ValueError:
            # It's a string, add quotes
            query += f" WHERE {filter_column} = '{filter_value}'"
    
    # Execute the query
    return spark.sql(query)

# Example usage:
# df_input_pyspark = get_data(spark)
# df_input_pyspark = get_data(spark, table='E2E_Optim_Forecast')
# df_input_pyspark = get_data(spark, table='E2E_Optim_Forecast', filter_column='input_table', filter_value='E2E_Optim_Forecast')
