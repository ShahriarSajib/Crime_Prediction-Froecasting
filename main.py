from train import (
    train_classification_model,
    train_forecasting_model
)

if __name__ == "__main__":

    print("Starting Crime Type Prediction Training...")
    train_classification_model()

    print("\nStarting Spatiotemporal Forecasting Training...")
    train_forecasting_model()