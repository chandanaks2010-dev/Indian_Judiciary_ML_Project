"""Compatibility entry point; trains the shared delay/disposal model bundle."""
from train_joint_models import main


if __name__ == "__main__":
    main(cv_only=True, fit_app=True)
