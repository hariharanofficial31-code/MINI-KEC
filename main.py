import sys
from view.dashboard_view import render_app
from controller.vision_controller import trigger_model_training, batch_slice_folder

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        print(trigger_model_training())
    elif len(sys.argv) > 1 and sys.argv[1] == "slice":
        batch_slice_folder()
    else:
        render_app()
