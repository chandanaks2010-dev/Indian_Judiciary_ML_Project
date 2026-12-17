"""Compatibility entry point; both models are always trained as one bundle."""
from train_joint_models import main


if __name__ == "__main__":
    main(cv_only=True, fit_app=True)
