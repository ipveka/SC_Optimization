# Libraries
import pandas as pd
import numpy as np
from scipy.stats import norm

# Optimizer
class Optimizer:
    # Init
    def __init__(self, df, primary_keys, date_col='date', ship_col='supply', inv_col='inventory', sales_col='sell_in', 
                 pred_col='prediction'):
        """
        Initialize the Optimizer with the given DataFrame and specifications.
        
        Args:
            df (pd.DataFrame): Supply chain data 
            primary_keys (list): List of columns that uniquely identify each entity for calculations
            date_col (str): Column name for time periods (default: 'date')
            ship_col (str): Column name for shipments/supply
            inv_col (str): Column name for inventory
            sales_col (str): Column name for sales/sell-in
            pred_col (str): Column name for sales forecast
        """
        # Store a reference to the dataframe instead of copying it
        self.df = df
        self.primary_keys = primary_keys
        self.date_col = date_col
        self.ship_col = ship_col
        self.inv_col = inv_col
        self.sales_col = sales_col
        self.pred_col = pred_col
        self.optimization_results = None
        self.summary_results = None
        
        # Create a primary key column for easier identification
        self._create_primary_key_column()
    
    def data_preparation(self):
        """
        Prepare the data by rounding key numeric columns up to 0 decimals (ceiling).
        
        This method rounds the shipment, inventory, sales, and prediction columns
        up to 0 decimals to ensure consistent data throughout the optimization process.
        
        Returns:
            pd.DataFrame: DataFrame with rounded values
        """
        # Check if dataframe is empty
        if self.df.empty:
            return self.df
            
        # Check if all required columns exist in the dataframe
        required_cols = [self.ship_col, self.inv_col, self.sales_col, self.pred_col]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"The following required columns are missing from the dataframe: {missing_cols}")
        
        # Round each column up to 0 decimals (ceiling) using .loc to avoid SettingWithCopyWarning
        self.df.loc[:, self.ship_col] = np.ceil(self.df[self.ship_col])
        self.df.loc[:, self.inv_col] = np.ceil(self.df[self.inv_col])
        self.df.loc[:, self.sales_col] = np.ceil(self.df[self.sales_col])
        self.df.loc[:, self.pred_col] = np.ceil(self.df[self.pred_col])
        
        return self.df
    
    def _create_primary_key_column(self):
        """Create a composite primary key column for easier entity identification"""
        # Check if dataframe is empty
        if self.df.empty:
            # If dataframe is empty, just add an empty primary_key column
            self.df['primary_key'] = pd.Series(dtype='str')
            return
            
        # Check if all primary key columns exist in the dataframe
        missing_cols = [col for col in self.primary_keys if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"The following primary key columns are missing from the dataframe: {missing_cols}")
        
        # Convert primary keys to strings and join with underscore - more efficient approach
        if len(self.primary_keys) == 1:
            # For single key, just convert to string
            self.df['primary_key'] = self.df[self.primary_keys[0]].astype(str)
        else:
            # For multiple keys, use a vectorized approach instead of apply
            self.df['primary_key'] = self.df[self.primary_keys].astype(str).agg('_'.join, axis=1)
    
    # Safety stock
    def calculate_safety_stock(self, service_level=0.95, method='z_score', 
                               lead_time_col=None, sample='train'):
        """
        Adds a safety stock column based on sales variability for specified sample.
        
        Args:
            service_level (float): Desired service level (default: 0.95)
            method (str): Method to calculate safety stock - 'z_score' or 'demand_variability'
            lead_time_col (str, optional): Column name for lead time
            sample (str): Sample type to use for calculations (default: 'train')
            
        Returns:
            pd.DataFrame: DataFrame with added safety_stock column
        """
        # Calculate z-score for the desired service level
        z_score = norm.ppf(service_level)
        
        # Filter for training data without copying
        train_mask = self.df['sample'] == sample
        
        # Handle different safety stock calculation methods
        if method == 'z_score':
            # Calculate safety stock using standard deviation of sales
            self._calculate_zscore_safety_stock(train_mask, z_score)
            
        elif method == 'demand_variability':
            # Calculate safety stock using demand and lead time variability
            if lead_time_col is None:
                raise ValueError("Lead time column is required for 'demand_variability' method.")
            self._calculate_variability_safety_stock(train_mask, z_score, lead_time_col)
        
        else:
            raise ValueError("Invalid method. Choose either 'z_score' or 'demand_variability'.")
        
        return self.df
    
    # Z-score for safety stock
    def _calculate_zscore_safety_stock(self, train_mask, z_score):
        """Calculate safety stock using z-score method"""
        # Group by primary_key and calculate statistics using the mask instead of a copied dataframe
        safety_stats = (self.df[train_mask].groupby('primary_key')
                       .agg({self.sales_col: ['std', 'mean']})
                       .droplevel(0, axis=1))
        
        # Calculate safety stock and round up to 0 decimals
        safety_stats['safety_stock'] = np.ceil(z_score * safety_stats['std']).fillna(0)
        
        # Apply safety stock values to main dataframe
        safety_stock_dict = safety_stats['safety_stock'].to_dict()
        self.df.loc[:, 'safety_stock'] = self.df['primary_key'].map(safety_stock_dict).fillna(0)
    
    # Variability for safety stock
    def _calculate_variability_safety_stock(self, train_mask, z_score, lead_time_col):
        """Calculate safety stock using demand and lead time variability"""
        # Use the training data mask instead of copying the dataframe
        train_data = self.df[train_mask]
        
        # Group by primary key and calculate statistics
        sales_stats = train_data.groupby('primary_key')[self.sales_col].agg(['std', 'mean'])
        lt_stats = train_data.groupby('primary_key')[lead_time_col].agg(['std', 'mean'])
        
        # Combine statistics
        combined_stats = pd.merge(
            sales_stats, lt_stats,
            left_index=True, right_index=True,
            suffixes=('_sales', '_lt')
        )
        
        # Calculate safety stock using demand variability formula and round up
        combined_stats['safety_stock'] = np.ceil(z_score * np.sqrt(
            (combined_stats['std_sales'] ** 2) * combined_stats['mean_lt'] +
            (combined_stats['mean_sales'] ** 2) * (combined_stats['std_lt'] ** 2)
        )).fillna(0)
        
        # Apply safety stock values to main dataframe
        safety_stock_dict = combined_stats['safety_stock'].to_dict()
        self.df.loc[:, 'safety_stock'] = self.df['primary_key'].map(safety_stock_dict).fillna(0)
    
    # Reorder point
    def calculate_reorder_point(self, lead_time_col=None, moving_average_weeks=13):
        """
        Calculate reorder points for each primary key combination.
        
        Args:
            lead_time_col (str, optional): Column name for lead time
            moving_average_weeks (int): Number of weeks to use for moving average calculation
            
        Returns:
            pd.DataFrame: DataFrame with added reorder_point column
        """
        # Filter for training data without copying
        train_mask = self.df['sample'] == 'train'
        
        # Initialize mean_sales dictionary
        mean_sales_dict = {}
        
        # Get unique primary keys
        unique_primary_keys = self.df[train_mask]['primary_key'].unique()
        
        # Sort training data by date once for all primary keys
        train_data = self.df[train_mask].sort_values(self.date_col)
        
        # Group by primary key to avoid looping through each primary key
        grouped_data = train_data.groupby('primary_key')
        
        # Calculate moving average for each primary key
        for primary_key, group in grouped_data:
            # If we have enough data, use the last N weeks for moving average
            if len(group) >= moving_average_weeks:
                # Get the last N weeks of data
                last_n_weeks = group.iloc[-moving_average_weeks:]
                # Calculate mean sales for the last N weeks
                mean_sales = last_n_weeks[self.sales_col].mean()
            else:
                # If we don't have enough data, use all available data
                mean_sales = group[self.sales_col].mean()
            
            # Store mean sales for this primary key
            mean_sales_dict[primary_key] = mean_sales
        
        # Add mean sales to dataframe using .loc to avoid SettingWithCopyWarning
        self.df.loc[:, 'mean_sales'] = self.df['primary_key'].map(mean_sales_dict).fillna(0)
        
        # Calculate reorder point
        if lead_time_col is None:
            # Without lead time, use safety stock as reorder point
            self.df.loc[:, 'reorder_point'] = np.ceil(self.df['safety_stock'])
        else:
            # With lead time, add expected demand during lead time to safety stock and round up
            self.df.loc[:, 'reorder_point'] = np.ceil(
                self.df['mean_sales'] * self.df[lead_time_col] + self.df['safety_stock']
            )
        
        return self.df
    
    # Order quantity
    def calculate_order_quantity(self, method='fixed', lead_time_col=None, periods=4):
        """
        Calculate order quantities for each primary key combination.
        
        Args:
            method (str): Method to calculate order quantity - 'fixed' or 'simple'
            lead_time_col (str, optional): Column name for lead time
            periods (int): Number of periods for order quantity calculation
            
        Returns:
            pd.DataFrame: DataFrame with added order_quantity column
        """
        if method == 'fixed':
            # Fixed order quantity based on average demand over specified periods and round up
            self.df.loc[:, 'order_quantity'] = np.ceil(self.df['mean_sales'] * periods)
            
        elif method == 'simple':
            # Order quantity based on demand during lead time
            if lead_time_col is None:
                raise ValueError("Lead time column is required for 'simple' method.")
            
            self.df.loc[:, 'order_quantity'] = np.ceil(self.df['mean_sales'] * self.df[lead_time_col])
            
        else:
            raise ValueError("Invalid method. Choose either 'fixed' or 'simple'.")
            
        return self.df
    
    # Run policies
    def run_policies(self, service_level=0.95, method='z_score', 
                     lead_time_col=None, order_quantity_method='fixed', 
                     periods=4):
        """
        Run all inventory policies in sequence, calculating policies on train data 
        and applying to both train and test data.
        
        Args:
            service_level (float): Desired service level for safety stock (default: 0.95)
            method (str): Method to calculate safety stock - 'z_score' or 'demand_variability'
            lead_time_col (str, optional): Column name for lead time
            order_quantity_method (str): Method to calculate order quantity - 'fixed' or 'simple'
            periods (int): Number of periods to use for fixed method (default: 4)
        
        Returns:
            pd.DataFrame: DataFrame with added safety_stock, reorder_point, and order_quantity columns
        """
        # Step 1: Calculate safety stock based on training data
        self.calculate_safety_stock(
            service_level=service_level, 
            method=method, 
            lead_time_col=lead_time_col,
            sample='train'
        )
        
        # Step 2: Calculate reorder point
        self.calculate_reorder_point(lead_time_col=lead_time_col)
        
        # Step 3: Calculate order quantity
        self.calculate_order_quantity(
            method=order_quantity_method, 
            lead_time_col=lead_time_col, 
            periods=periods
        )
        
        return self.df
        
    # Run simulation
    def run_simulation(self, cutoff_col='cutoff', strategy='simple', service_level=0.95, 
                       method='z_score', order_quantity_method='fixed', periods=4,
                       lead_time_col=None, moving_average_weeks=13):
        """
        Run inventory simulation using the specified strategy.
        
        This method simulates inventory management using the specified strategy.
        It calculates policies for each cutoff based on its training data.
        
        Args:
            cutoff_col (str): Column name for cutoff identifier
            strategy (str): Inventory strategy to use - 'simple', 'reorder_point', or 'min_max'
            service_level (float): Service level for safety stock calculation
            method (str): Method for safety stock calculation - 'z_score' or 'empirical'
            order_quantity_method (str): Method for order quantity calculation - 'fixed' or 'simple'
            periods (int): Number of periods for order quantity calculation
            lead_time_col (str, optional): Column name for lead time. If None, lead time is not used.
            moving_average_weeks (int): Number of weeks to use for moving average calculation
            
        Returns:
            pd.DataFrame: DataFrame with simulation results
        """
        # Get unique cutoff dates
        unique_cutoffs = self.df[cutoff_col].unique()
        total_cutoffs = len(unique_cutoffs)
        
        # Initialize progress tracking
        processed_cutoffs = 0
        last_progress_percentage = 0
        
        # Process each cutoff date
        for cutoff in unique_cutoffs:
            # Create a mask for this cutoff
            cutoff_mask = self.df[cutoff_col] == cutoff
            
            # Create a clean copy of the data for this cutoff to avoid SettingWithCopyWarning
            cutoff_data = self.df[cutoff_mask].copy()
            
            # We create a new optimizer instance for each cutoff to avoid interference
            cutoff_optimizer = Optimizer(
                df=cutoff_data,
                primary_keys=self.primary_keys,
                date_col=self.date_col,
                inv_col=self.inv_col,
                ship_col=self.ship_col,
                sales_col=self.sales_col,
                pred_col=self.pred_col
            )
            
            # Calculate safety stock
            cutoff_optimizer.calculate_safety_stock(
                service_level=service_level,
                lead_time_col=lead_time_col,
                method=method
            )
            
            # Calculate reorder point
            cutoff_optimizer.calculate_reorder_point(
                lead_time_col=lead_time_col,
                moving_average_weeks=moving_average_weeks
            )
            
            # Calculate order quantity
            cutoff_optimizer.calculate_order_quantity(
                method=order_quantity_method,
                lead_time_col=lead_time_col,
                periods=periods
            )
            
            # Get policy data for this cutoff
            policy_df = cutoff_optimizer.df
            
            if policy_df is not None and not policy_df.empty:
                # Get test data mask for this cutoff
                test_mask = cutoff_mask & (self.df['sample'] == 'test')
                
                # Process each primary key
                for primary_key in policy_df['primary_key'].unique():
                    # Get policy for this primary key
                    policy = policy_df[policy_df['primary_key'] == primary_key].iloc[0]
                    
                    # Get test data mask for this primary key
                    pk_test_mask = test_mask & (self.df['primary_key'] == primary_key)
                    
                    # Apply policy to test data
                    if pk_test_mask.any():  # Only update if there are matching rows
                        self.df.loc[pk_test_mask, 'safety_stock'] = policy['safety_stock']
                        self.df.loc[pk_test_mask, 'reorder_point'] = policy['reorder_point']
                        self.df.loc[pk_test_mask, 'order_quantity'] = policy['order_quantity']
            
            # Update progress
            processed_cutoffs += 1
            progress_percentage = int((processed_cutoffs / total_cutoffs) * 100)
            
            # Print progress every 10%
            if progress_percentage >= last_progress_percentage + 10 or processed_cutoffs == total_cutoffs:
                print(f"Simulation progress: {progress_percentage}% ({processed_cutoffs}/{total_cutoffs} cutoffs processed)")
                last_progress_percentage = (progress_percentage // 10) * 10
        
        # Create orders using the specified strategy - avoid copying the dataframe
        self.df = self.create_orders(self.df, strategy)
        
        return self.df
    
    # Create orders
    def create_orders(self, df, strategy='simple'):
        """
        Create orders based on the specified strategy.
        
        Args:
            df (pd.DataFrame): DataFrame with inventory data
            strategy (str): Strategy to use ('simple', 'reorder_point', 'min_max')
            
        Returns:
            pd.DataFrame: DataFrame with simulated orders and inventory
        """
        # Define strategy-specific column names
        ship_col = f'{self.ship_col}_{strategy}'
        inv_col = f'{self.inv_col}_{strategy}'
        
        # Initialize columns with zeros
        df[ship_col] = 0
        df[inv_col] = 0
        
        # Create a group key for each unique combination of primary keys and cutoff
        if 'cutoff' in df.columns:
            # Include cutoff in the group key to handle each cutoff separately
            group_key_cols = self.primary_keys + ['cutoff']
            # Use a more efficient approach to create group keys
            if len(group_key_cols) == 1:
                df['group_key'] = df[group_key_cols[0]].astype(str)
            else:
                df['group_key'] = df[group_key_cols].astype(str).agg('_'.join, axis=1)
        else:
            # Just use primary keys if no cutoff column
            if len(self.primary_keys) == 1:
                df['group_key'] = df[self.primary_keys[0]].astype(str)
            else:
                df['group_key'] = df[self.primary_keys].astype(str).agg('_'.join, axis=1)
        
        # Get unique group keys
        unique_groups = df['group_key'].unique()
        total_groups = len(unique_groups)
        
        # Progress tracking variables
        processed_groups = 0
        last_progress_percentage = 0
        print(f"Creating orders for {total_groups} groups using {strategy} strategy...")
        
        # Process each group sequentially
        for group_key in unique_groups:
            # Get data for this group - use mask instead of filtering
            group_mask = df['group_key'] == group_key
            
            # Skip if empty
            if not group_mask.any():
                continue
            
            # Filter for train and test - use masks instead of filtering
            train_mask = group_mask & (df['sample'] == 'train')
            test_mask = group_mask & (df['sample'] == 'test')
            
            # Skip if no test data
            if not test_mask.any():
                continue
            
            # Get train and test data indices for efficient access
            train_indices = df[train_mask].sort_values(self.date_col).index
            test_indices = df[test_mask].sort_values(self.date_col).index
            
            # Skip if no train or test data
            if len(train_indices) == 0 or len(test_indices) == 0:
                continue
            
            # Initialize first row of test data with last inventory from train data
            last_train_inv = df.loc[train_indices[-1], self.inv_col]
            # Subtract the prediction for the first test row to account for expected sales
            first_test_pred = df.loc[test_indices[0], self.pred_col]
            df.loc[test_indices[0], inv_col] = max(0, last_train_inv - first_test_pred)
                
            # Simulate for each date in test data after the first
            for i in range(1, len(test_indices)):
                # Get previous day's inventory
                prev_inventory = df.loc[test_indices[i-1], inv_col]
                
                # Get current day's values
                current_sales = df.loc[test_indices[i], self.pred_col]
                reorder_point = df.loc[test_indices[i], 'reorder_point']
                safety_stock = df.loc[test_indices[i], 'safety_stock']
                order_quantity = df.loc[test_indices[i], 'order_quantity']
                
                # Calculate shipment based on strategy
                ship_quantity = 0
                
                # Order fixed quantity when below reorder point
                if strategy == 'simple':
                    if prev_inventory <= reorder_point:
                        ship_quantity = order_quantity
                
                # Order up to target level when below reorder point
                elif strategy == 'reorder_point':
                    if prev_inventory <= reorder_point:
                        ship_quantity = reorder_point + order_quantity - prev_inventory
                
                # Order up to max when below min
                elif strategy == 'min_max':
                    if prev_inventory <= safety_stock:
                        ship_quantity = safety_stock + order_quantity - prev_inventory
                
                # Update simulated shipment and inventory
                df.loc[test_indices[i], ship_col] = ship_quantity
                df.loc[test_indices[i], inv_col] = prev_inventory + ship_quantity - current_sales
            
            # Update progress
            processed_groups += 1
            progress_percentage = int((processed_groups / total_groups) * 100)
            
            # Print progress every 10%
            if progress_percentage >= last_progress_percentage + 10 or processed_groups == total_groups:
                print(f"Order creation progress: {progress_percentage}% ({processed_groups}/{total_groups} groups processed)")
                last_progress_percentage = (progress_percentage // 10) * 10
        
        # Remove temporary group key
        df.drop('group_key', axis=1, inplace=True)
        
        return df
    
    # Evaluate simulation
    def evaluate_simulation(self, cutoff_col='cutoff', strategy='simple'):
        """
        Evaluate the simulation results for a specific strategy.
        
        Args:
            cutoff_col (str): Column name for cutoff identifier
            strategy (str): Strategy to evaluate
            
        Returns:
            pd.DataFrame: DataFrame with evaluation metrics
        """
        # Get test data (sample = 'test') without copying
        test_mask = self.df['sample'] == 'test'
        
        # If test data is empty, return an empty DataFrame with the expected columns
        if not test_mask.any():
            return pd.DataFrame(columns=[
                'primary_key', cutoff_col, 'service_level', f'{self.inv_col}_{strategy}', 
                self.sales_col, self.pred_col, f'{self.ship_col}_{strategy}', 'inventory_turnover', 
                'stockout', 'order_count'
            ])
        
        # Find combinations of primary_key and cutoff where there's training data
        train_df = self.df[self.df['sample'] == 'train']
        valid_combinations = train_df.groupby(['primary_key', cutoff_col]).size().reset_index()
        valid_combinations = valid_combinations.rename(columns={0: 'count'})
        valid_combinations = valid_combinations[valid_combinations['count'] > 0]
        
        # If no valid combinations, return empty DataFrame
        if valid_combinations.empty:
            print(f"No valid primary_key and cutoff combinations with training data found")
            return pd.DataFrame(columns=[
                'primary_key', cutoff_col, 'service_level', f'{self.inv_col}_{strategy}', 
                self.sales_col, self.pred_col, f'{self.ship_col}_{strategy}', 'inventory_turnover', 
                'stockout', 'order_count'
            ])
        
        # Get test data for calculations
        test_df = self.df[test_mask].copy()
        
        # Create a key for joining
        test_df['combo_key'] = test_df['primary_key'] + '_' + test_df[cutoff_col].astype(str)
        valid_combinations['combo_key'] = valid_combinations['primary_key'] + '_' + valid_combinations[cutoff_col].astype(str)
        
        # Filter test data for valid combinations
        valid_combo_keys = set(valid_combinations['combo_key'])
        valid_test_mask = test_df['combo_key'].isin(valid_combo_keys)
        
        # If no valid test data after filtering, return empty DataFrame
        if not valid_test_mask.any():
            print(f"No test data found for valid primary_key and cutoff combinations")
            return pd.DataFrame(columns=[
                'primary_key', cutoff_col, 'service_level', f'{self.inv_col}_{strategy}', 
                self.sales_col, self.pred_col, f'{self.ship_col}_{strategy}', 'inventory_turnover', 
                'stockout', 'order_count'
            ])
        
        # Filter test data to only include rows with valid combinations
        filtered_test_df = test_df[valid_test_mask]
        
        # Drop the temporary combo_key column
        filtered_test_df = filtered_test_df.drop('combo_key', axis=1)
        
        # Get strategy-specific column names
        strategy_ship_col = f'{self.ship_col}_{strategy}'
        strategy_inv_col = f'{self.inv_col}_{strategy}'
        
        # Create a DataFrame for metrics calculation
        metrics_df = pd.DataFrame()
        metrics_df['primary_key'] = filtered_test_df['primary_key']
        metrics_df[cutoff_col] = filtered_test_df[cutoff_col]
        
        # Calculate service level using ACTUAL sales instead of predictions
        # Service level = min(1, inventory / actual_sales)
        metrics_df['service_level'] = filtered_test_df.apply(
            lambda x: min(1.0, x[strategy_inv_col] / x[self.sales_col]) if x[self.sales_col] > 0 else 1.0, 
            axis=1
        )
        
        # Inventory turnover = actual_sales / inventory (if inventory > 0)
        metrics_df['inventory_turnover'] = filtered_test_df.apply(
            lambda x: x[self.sales_col] / x[strategy_inv_col] if x[strategy_inv_col] > 0 else 0.0,
            axis=1
        )
        
        # Calculate stockout instances (when inventory <= 0)
        metrics_df['stockout'] = (filtered_test_df[strategy_inv_col] <= 0).astype(int)
        
        # Count orders (non-zero shipments)
        metrics_df['order_count'] = (filtered_test_df[strategy_ship_col] > 0).astype(int)
        
        # Add required columns from test data
        metrics_df[strategy_inv_col] = filtered_test_df[strategy_inv_col]
        metrics_df[self.sales_col] = filtered_test_df[self.sales_col]
        metrics_df[self.pred_col] = filtered_test_df[self.pred_col]
        metrics_df[strategy_ship_col] = filtered_test_df[strategy_ship_col]
        
        # Group by primary key and cutoff date
        metrics_dict = {
            strategy_ship_col: 'sum',
            strategy_inv_col: 'mean',
            self.sales_col: 'sum',
            self.pred_col: 'sum',
            'service_level': 'mean',
            'inventory_turnover': 'mean',
            'stockout': 'sum',
            'order_count': 'sum'
        }
        
        # Group by primary key and cutoff date to get metrics
        metrics = metrics_df.groupby(['primary_key', cutoff_col]).agg(metrics_dict).reset_index()
        
        # Calculate average order size (handle division by zero)
        metrics['avg_order'] = metrics.apply(
            lambda x: x[strategy_ship_col] / x['order_count'] if x['order_count'] > 0 else 0,
            axis=1
        )
        
        # Rename columns for clarity
        rename_dict = {
            'service_level': 'avg_service_level',
            strategy_inv_col: 'avg_inventory',
            self.sales_col: 'total_actual_sales',
            self.pred_col: 'total_predicted_sales',
            strategy_ship_col: 'total_shipments',
            'stockout': 'stockout_instances',
            'avg_order': 'avg_order'
        }
        
        metrics = metrics.rename(columns=rename_dict)
        
        # Calculate total orders (non-zero shipments)
        metrics['total_orders'] = metrics['order_count']
        
        # Drop the temporary column
        metrics = metrics.drop('order_count', axis=1)
        
        # Round all numeric columns to 2 decimal places
        numeric_cols = metrics.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
            metrics[col] = metrics[col].round(2)
        
        return metrics
    
    # Compare strategies
    def compare_strategies(self, cutoff_col='cutoff', strategies=['simple', 'reorder_point', 'min_max'], skip_simulation=False):
        """
        Compare different inventory strategies side by side, including actual shipments as a baseline.
        
        Args:
            cutoff_col (str): Column name for cutoff identifier
            strategies (list): List of strategies to compare
            skip_simulation (bool): If True, assumes simulations have already been run and skips re-running them
            
        Returns:
            pd.DataFrame: DataFrame with performance metrics by strategy
        """
        # Store reference to original DataFrame
        original_df = self.df
        
        # Add 'actual' as a baseline strategy if not already included
        all_strategies = strategies.copy()
        if 'actual' not in all_strategies:
            all_strategies.append('actual')
        
        # Run each strategy and collect results
        all_results = []
        
        for strategy in all_strategies:
            # For 'actual' strategy, use actual shipments as the simulated shipments
            if strategy == 'actual':
                # Reset to original DataFrame
                self.df = original_df
                
                # Create columns for simulated shipments and inventory using actual values
                sim_ship_col = f'{self.ship_col}_{strategy}'
                sim_inv_col = f'{self.inv_col}_{strategy}'
                
                # Copy actual shipments to simulated shipments column
                self.df[sim_ship_col] = self.df[self.ship_col]
                
                # Copy actual inventory to simulated inventory column
                self.df[sim_inv_col] = self.df[self.inv_col]
            elif not skip_simulation:
                # Run simulation with current strategy if not skipping simulations
                self.df = original_df
                self.run_simulation(cutoff_col=cutoff_col, strategy=strategy)
            else:
                # If skipping simulations, check if the strategy columns exist
                sim_ship_col = f'{self.ship_col}_{strategy}'
                if sim_ship_col not in self.df.columns:
                    raise ValueError(f"Simulation for strategy '{strategy}' has not been run. Run simulation first or set skip_simulation=False.")
            
            # Evaluate results
            metrics = self.evaluate_simulation(cutoff_col=cutoff_col, strategy=strategy)
            
            # Add strategy column
            metrics['strategy'] = strategy
            
            all_results.append(metrics)
        
        # Restore original DataFrame
        self.df = original_df
        
        # Combine results from all strategies
        combined_results = pd.concat(all_results, ignore_index=True)
        
        # Create a high-level summary by aggregating across all products and cutoffs
        summary = self._create_summary_table(combined_results)
        self.summary_results = summary
        
        return combined_results
    
    def _create_summary_table(self, combined_results):
        """
        Create a high-level summary table by aggregating metrics across all products and cutoffs.
        
        Args:
            combined_results (pd.DataFrame): Combined results from all strategies
            
        Returns:
            pd.DataFrame: Summary table with aggregated metrics by strategy
        """
        # Define the exact columns we want in the summary table in the specified order
        summary_metrics = {
            'total_shipments': 'sum',
            'avg_inventory': 'mean',
            'total_actual_sales': 'sum',
            'stockout_instances': 'sum',
            'inventory_turnover': 'mean',
            'total_orders': 'sum',
            'avg_service_level': 'mean'
        }
        
        # Group by strategy and aggregate metrics
        summary = combined_results.groupby('strategy').agg(summary_metrics).reset_index()
        
        # Calculate additional high-level metrics
        # Inventory efficiency (sales to inventory ratio)
        summary['inventory_efficiency'] = summary['total_actual_sales'] / summary['avg_inventory']
        
        # Order efficiency (sales to shipments ratio)
        summary['order_efficiency'] = summary['total_actual_sales'] / summary['total_shipments']
        
        # Round all numeric columns to 2 decimal places
        numeric_cols = summary.select_dtypes(include=['float64', 'int64']).columns
        for col in numeric_cols:
            summary[col] = summary[col].round(2)
        
        # Format metrics for readability
        for col in summary.columns:
            if col == 'strategy':
                continue
            elif 'rate' in col or 'level' in col:
                # Format percentages
                summary[col] = summary[col].apply(lambda x: f"{x*100:.2f}%" if pd.notnull(x) else "N/A")
            elif col in ['avg_inventory', 'order_efficiency', 'inventory_efficiency', 'inventory_turnover']:
                # Format floats
                summary[col] = summary[col].apply(lambda x: f"{x:.2f}" if pd.notnull(x) else "N/A")
            elif col in ['total_actual_sales', 'total_shipments', 'stockout_instances', 'total_orders']:
                # Format integers
                summary[col] = summary[col].apply(lambda x: f"{int(x)}" if pd.notnull(x) else "N/A")
        
        return summary
    
    def get_summary_results(self):
        """
        Get the high-level summary results from the last comparison.
        
        Returns:
            pd.DataFrame: Summary table with aggregated metrics by strategy
        """
        if self.summary_results is None:
            raise ValueError("Run compare_strategies before getting summary results.")
        
        return self.summary_results
    
    # Get primary keys
    def get_primary_keys(self):
        """
        Get the unique primary keys from the data.
        
        Returns:
            list: List of unique primary keys
        """
        if self.df is None or self.df.empty:
            return []
        
        if 'primary_key' in self.df.columns:
            return self.df['primary_key'].unique().tolist()
        
        # If primary_key column doesn't exist, try to construct from primary_keys
        if self.primary_keys:
            # Make sure all primary key columns exist in the dataframe
            if all(key in self.df.columns for key in self.primary_keys):
                # Create primary key column temporarily
                self.df['temp_primary_key'] = self.df.apply(
                    lambda x: '_'.join(str(x[key]) for key in self.primary_keys),
                    axis=1
                )
                
                # Get unique values
                primary_keys = self.df['temp_primary_key'].unique().tolist()
                
                # Remove temporary column
                self.df = self.df.drop('temp_primary_key', axis=1)
                
                return primary_keys
        
        return []
    
    # Get test data
    def get_test_data(self, primary_key, cutoff):
        """
        Get the test data for a specific product and cutoff.
        
        Args:
            primary_key (str): Primary key of the product
            cutoff (str or pd.Timestamp): Cutoff date
        
        Returns:
            pd.DataFrame: Test data for the product and cutoff
        """
        if self.df is None or self.df.empty:
            return None
        
        # Convert cutoff to string for comparison if needed
        if not isinstance(cutoff, str):
            cutoff = str(cutoff)
        
        # Filter for the product and cutoff
        if 'primary_key' in self.df.columns:
            product_mask = self.df['primary_key'] == primary_key
        else:
            # Try to construct primary key from components
            product_mask = False
            if self.primary_keys:
                # Extract components from the primary key
                components = primary_key.split('_')
                if len(components) == len(self.primary_keys):
                    # Create a mask for each component
                    product_mask = True
                    for i, key in enumerate(self.primary_keys):
                        if key in self.df.columns:
                            product_mask = product_mask & (self.df[key].astype(str) == components[i])
    
        # Filter for the cutoff
        cutoff_mask = self.df['cutoff'].astype(str) == cutoff
        
        # Filter for test data
        test_mask = self.df['sample'] == 'test'
        
        # Combine masks
        combined_mask = product_mask & cutoff_mask & test_mask
        
        # Return filtered data
        filtered_data = self.df[combined_mask].copy()
        
        return filtered_data