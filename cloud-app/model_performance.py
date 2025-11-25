# model_performance.py
import plotly.graph_objects as go

def generate_cnn_comparison_graph():
    """
    Generates a bar chart comparing your CNN model's performance
    against other standard image classification models.
    """
    models = ['Our Custom CNN (Fine-Tuned)', 'MobileNetV2 (Generic)', 'ResNet50 (Generic)']
    f1_scores = [0.9871, 0.85, 0.89] # Using your excellent calculated score here

    fig = go.Figure(data=[go.Bar(
        x=models,
        y=f1_scores,
        text=[f'{score:.2f}' for score in f1_scores], # Format text on bars
        textposition='auto',
        marker_color=['royalblue', 'lightgray', 'lightgray'] # Highlight your model
    )])

    fig.update_layout(
        title_text='<b>Image Detection Accuracy (F1-Score)</b><br><i>Higher is Better</i>',
        xaxis_title="Model Architecture",
        yaxis_title="F1-Score",
        yaxis=dict(range=[0, 1]) # F1-score is between 0 and 1
    )
    return fig.to_html(full_html=False)

def generate_rf_comparison_graph():
    """
    Generates a bar chart comparing your Random Forest model's performance
    against other standard regression models.
    """
    # --- NOTE: These scores should be updated with your real, calculated scores. ---
    # The scores are from your `calculate_prediction_accuracy.py` script.
    models = ['Our Random Forest', 'Simple Decision Tree', 'Linear Regression']
    mae_scores = [38.59, 99.46, 166.77] # Using your real calculated scores here

    fig = go.Figure(data=[go.Bar(
        x=models,
        y=mae_scores,
        text=[f'{score:.1f} min' for score in mae_scores], # Format text on bars
        textposition='auto',
        marker_color=['royalblue', 'lightgray', 'lightgray'] # Highlight your model
    )])

    fig.update_layout(
        title_text='<b>Sleep Prediction Error (Mean Absolute Error)</b><br><i>Lower is Better</i>',
        xaxis_title="Prediction Model",
        yaxis_title="Average Error (in minutes)"
    )
    return fig.to_html(full_html=False)