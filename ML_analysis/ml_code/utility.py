# file to add nice for specific checks

import numpy as np
# for the train set, to see if we overfit
from sklearn.metrics import accuracy_score



def print_acc_score(y,y_pred,threshold):
    # Ensure y_train_pred is binary before computing accuracy
    if not np.array_equal(np.unique(y_pred), [0, 1]):
        y_pred_binary = (y_pred >= threshold).astype(int)
    else:
        y_pred_binary = y_pred
    train_accuracy = accuracy_score(y, y_pred_binary)
    print(f"Training Accuracy: {train_accuracy:.4f}")

def generate_save_name(selected_dataset, selected_model=None, best_params=None,target_optimizer=None, max_length=200,task=None):
    """
    Generates a filename-friendly string from selected dataset, model, and best hyperparameters.

    Args:
        selected_dataset (str): Name of the selected dataset.
        selected_model (str): Name of the selected model.
        best_params (dict): Dictionary of best hyperparameters.
        max_length (int): Maximum allowed length for the filename (default: 200).

    Returns:
        str: A cleaned filename string.
    """
    if best_params is None and selected_model is None:
        # Create a valid filename
        save_name = f"{selected_dataset}"
    else:
        # Filter only numerical and string hyperparameters
        filtered_params = {k: v for k, v in best_params.items() if isinstance(v, (int, float, str))}

        # Convert dictionary to a string-friendly format
        params_str = "_".join(f"{key}_{value}" for key, value in filtered_params.items())

        # Ensure the filename has no spaces or special characters
        params_str = params_str.replace(" ", "_").replace("{", "").replace("}", "").replace(":", "").replace(",", "_")

        # Create a valid filename
        if target_optimizer is not None:
            save_name = f"{task}_{selected_dataset}_{selected_model}_{target_optimizer}_hyperparam_{params_str}"
        else:
            save_name = f"{task}_{selected_dataset}_{selected_model}_hyperparam_{params_str}"
        # Ensure filename does not exceed the length limit (Windows has a 255 character limit)
        if len(save_name) > max_length:
            save_name = save_name[:max_length]  # Truncate if too long

        print("Final Save Name:", save_name)

    return save_name

def interpolate_colors(color_start, color_end, n):
    """
    Returns a list of n interpolated hex colors between two hex colors.
    """
    import matplotlib.colors as mcolors
    start_rgb = np.array(mcolors.to_rgb(color_start))
    end_rgb = np.array(mcolors.to_rgb(color_end))
    interpolated_colors = [
        mcolors.to_hex(start_rgb + (end_rgb - start_rgb) * i / max(n - 1, 1))
        for i in range(n)
    ]
    return interpolated_colors