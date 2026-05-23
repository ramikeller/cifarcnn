use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::vision::{Annotation, ImageDatasetItem, PixelDepth},
    },
    prelude::*,
};

pub const NUM_CLASSES: usize = 10;
pub const IMAGE_SIZE: usize = 32;

pub const CLASS_NAMES: [&str; NUM_CLASSES] = [
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
];

#[derive(Clone, Debug)]
pub struct CifarBatch<B: Backend> {
    pub images: Tensor<B, 4>,       // [batch, 3, 32, 32]
    pub targets: Tensor<B, 1, Int>, // [batch]
}

#[derive(Clone)]
pub struct CifarBatcher;

impl<B: Backend> Batcher<B, ImageDatasetItem, CifarBatch<B>> for CifarBatcher {
    fn batch(&self, items: Vec<ImageDatasetItem>, device: &B::Device) -> CifarBatch<B> {
        let images = items
            .iter()
            .map(|item| {
                // Pixels are stored in HWC order (height, width, channel) as u8.
                let pixels: Vec<f32> = item.image.iter()
                    .map(|p| match p {
                        PixelDepth::U8(v) => *v as f32 / 255.0,
                        PixelDepth::U16(v) => *v as f32 / 65535.0,
                        PixelDepth::F32(v) => *v,
                    })
                    .collect();

                // Reshape [H, W, C] → [C, H, W] via permute so conv layers see channel-first.
                let data = TensorData::new(pixels, [IMAGE_SIZE, IMAGE_SIZE, 3]);
                Tensor::<B, 3>::from_data(data, device).permute([2, 0, 1])
            })
            .collect();

        let targets = items
            .iter()
            .map(|item| {
                let label = match item.annotation {
                    Annotation::Label(l) => l as i64,
                    _ => panic!("Expected a single class label"),
                };
                Tensor::<B, 1, Int>::from_data([label], device)
            })
            .collect();

        CifarBatch {
            images: Tensor::stack(images, 0),
            targets: Tensor::cat(targets, 0),
        }
    }
}
