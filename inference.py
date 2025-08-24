import argparse
from PIL import Image
from ultralytics import YOLO


def create_model(model_checkpoint: str) -> YOLO:
    model = YOLO(model_checkpoint)
    model.eval()
    return model


def inference(model: YOLO, image: str | Image.Image) -> list:
    results = model.predict(source=image)
    # TODO: parse
    return results


def __test__(model_chkpt: str, source: str):
    model = create_model(model_chkpt)
    image = Image.open(source)
    results = inference(model, image)
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to the model checkpoint")
    parser.add_argument("--source", type=str, required=True, help="Path to the image or video file")
    args = parser.parse_args()

    __test__(args.model, args.source)
