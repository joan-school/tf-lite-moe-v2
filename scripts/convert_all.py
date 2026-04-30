import tensorflow as tf
from pathlib import Path

def convert(model_name):
    print(f"Converting {model_name}...")

    model_dir = Path("models") / "experts" / model_name
    output_path = model_dir / f"{model_name}.tflite"

    if output_path.exists():
        print(f"{output_path} already exists; skipping to avoid overwrite.")
        return

    exported_saved_model_dir = model_dir / "exported_model" / "saved_model"
    direct_saved_model_dir = model_dir / "saved_model"
    saved_model_dir = (
        exported_saved_model_dir
        if exported_saved_model_dir.exists()
        else direct_saved_model_dir
    )

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))

    # 🔥 FIX HERE
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS
    ]

    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)

    print(f"{model_name} saved at {output_path}")

convert("kitchen_pretrained")
convert("display_pretrained")
convert("kitchen")
convert("display")
convert("climate")
