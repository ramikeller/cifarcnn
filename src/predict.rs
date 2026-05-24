use burn::{prelude::*, record::{CompactRecorder, Recorder}};
use image::imageops::FilterType;

use crate::{
    data::{CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES},
    model::CnnConfig,
};

pub fn predict<B: Backend>(artifact_dir: &str, image_path: &str, device: B::Device) {
    let checkpoint_dir = format!("{artifact_dir}/checkpoint");
    let epoch = latest_epoch(&checkpoint_dir)
        .expect("No checkpoint found — run `train` first");

    let record = CompactRecorder::new()
        .load(format!("{checkpoint_dir}/model-{epoch}").into(), &device)
        .expect("Failed to load model weights");

    let model = CnnConfig::new(NUM_CLASSES)
        .init::<B>(&device)
        .load_record(record);

    // Resize to 32×32 RGB and normalize pixels to [0, 1], matching the batcher.
    let img = image::open(image_path)
        .expect("Failed to open image")
        .resize_exact(IMAGE_SIZE as u32, IMAGE_SIZE as u32, FilterType::Triangle)
        .to_rgb8();

    let pixels: Vec<f32> = img
        .pixels()
        .flat_map(|p| p.0.iter().map(|&v| v as f32 / 255.0))
        .collect();

    // HWC layout → CHW, then add a batch dimension: [3, 32, 32] → [1, 3, 32, 32].
    let tensor = Tensor::<B, 3>::from_data(
        TensorData::new(pixels, [IMAGE_SIZE, IMAGE_SIZE, 3]),
        &device,
    )
    .permute([2, 0, 1])
    .unsqueeze::<4>();

    let logits = model.forward(tensor); // [1, 10]

    // Pick the class with the highest score.
    let class_idx = logits
        .argmax(1)
        .into_data()
        .to_vec::<i32>()
        .unwrap()[0] as usize;

    println!("Predicted: {} (class index {})", CLASS_NAMES[class_idx], class_idx);
}

fn latest_epoch(checkpoint_dir: &str) -> Option<usize> {
    std::fs::read_dir(checkpoint_dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.strip_prefix("model-")
                .and_then(|s| s.strip_suffix(".mpk"))
                .and_then(|s| s.parse::<usize>().ok())
        })
        .max()
}
