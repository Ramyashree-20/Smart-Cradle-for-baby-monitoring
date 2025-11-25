# baby_sleep_analyzer.py 

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from datetime import timedelta, datetime

def create_feature_dataframe(log_file="sleep_log.csv", min_duration_minutes=1):
    """
    Loads, cleans the raw log data, and engineers features for the model.
    """
    try:
        df = pd.read_csv(log_file)
        if len(df) < 2: return None
        
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.sort_values('timestamp', inplace=True)
        
        df['state_change'] = df['detected_state'] != df['detected_state'].shift(1)
        events = df[df['state_change'] == True].copy()
        
        events['duration_minutes'] = events['timestamp'].diff().dt.total_seconds().shift(-1) / 60
        
        events = events[events['duration_minutes'] >= min_duration_minutes]
        
        return events.dropna()
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None

def generate_sleep_graph():
    """Generates a line chart of sleep patterns and predictions."""
    processed_data = create_feature_dataframe()
    
    if processed_data is None or processed_data.empty:
        return "<p>Not enough stable sleep/wake data logged to generate a graph.</p>"

    fig = go.Figure()

    # Data for the Step Chart
    plot_x = []
    plot_y = []
    for _, row in processed_data.iterrows():
        plot_x.append(row['timestamp'])
        plot_y.append(1 if row['detected_state'] == 'sleep' else 0)
    
    if not processed_data.empty:
        last_row = processed_data.iloc[-1]
        end_time = last_row['timestamp'] + timedelta(minutes=last_row['duration_minutes'])
        plot_x.append(end_time)
        plot_y.append(plot_y[-1])

    fig.add_trace(go.Scatter(
        x=plot_x, y=plot_y, mode='lines',
        line=dict(shape='hv', color='royalblue', width=2),
        fill='tozeroy', fillcolor='rgba(173, 216, 230, 0.5)',
        hoverinfo='none'
    ))

    # --- PREDICTION LOGIC (NOW CORRECTED) ---
    awake_periods = processed_data[processed_data['detected_state'] == 'awake'].copy()
    sleep_periods = processed_data[processed_data['detected_state'] == 'sleep'].copy()
    
    # Conditions to attempt a prediction
    can_predict = (
        len(awake_periods) >= 2 and 
        len(sleep_periods) >= 2 and 
        processed_data.iloc[-1]['detected_state'] == 'awake'
    )

    if can_predict:
        feature_list = []
        # Create features for each historical sleep period to learn from
        for index, sleep_row in sleep_periods.iterrows():
            # Find the awake period that happened right BEFORE this sleep period
            prev_awake = awake_periods[awake_periods['timestamp'] < sleep_row['timestamp']].iloc[-1:]
            
            if not prev_awake.empty:
                prev_awake_row = prev_awake.iloc[0]
                feature_list.append({
                    'hour_of_day': sleep_row['timestamp'].hour, # Hour when sleep started
                    'prev_awake_duration': prev_awake_row['duration_minutes'],
                    'sleep_duration': sleep_row['duration_minutes'] # This is what we will predict
                })
        
        if len(feature_list) >= 2: # Need at least 2 data points to train
            training_df = pd.DataFrame(feature_list)
            
            X = training_df[['hour_of_day', 'prev_awake_duration']]
            y = training_df['sleep_duration']
            
            model = RandomForestRegressor(n_estimators=50, random_state=42)
            model.fit(X, y)
            
            # Now, create features for the CURRENT awake period to make a prediction
            last_awake_event = processed_data.iloc[-1]
            current_awake_start_time = last_awake_event['timestamp']
            
            # Calculate the duration of the current awake period so far
            current_awake_duration = (datetime.now() - current_awake_start_time).total_seconds() / 60

            features_to_predict = pd.DataFrame([{
                'hour_of_day': [datetime.now().hour], # Predict based on current time
                'prev_awake_duration': [current_awake_duration]
            }])
            
            predicted_sleep_duration = model.predict(features_to_predict)[0]
            
            # Predict the start of the next sleep time
            predicted_nap_time = datetime.now() + timedelta(minutes=predicted_sleep_duration)

            fig.add_vline(x=predicted_nap_time, line_width=2, line_dash="dash", line_color="red")
            fig.add_annotation(
                x=predicted_nap_time, y=0.95, yref="paper",
                text=f"Predicted Sleep: {predicted_nap_time.strftime('%H:%M')}",
                showarrow=True, arrowhead=1, ax=0, ay=-40
            )

    fig.update_layout(
        title_text='Baby Sleep Timeline', showlegend=False, height=350,
        xaxis_title="Time of Day", yaxis_title="State"
    )
    fig.update_xaxes(tickformat="%H:%M\n%b %d", ticklabelmode="period")
    fig.update_yaxes(tickvals=[0, 1], ticktext=['Awake', 'Sleep'], range=[-0.1, 1.1])

    return fig.to_html(full_html=False)