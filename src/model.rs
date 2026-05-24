use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{MaxPool2d, MaxPool2dConfig},
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
    },
    prelude::*,
};

// Three conv blocks to handle CIFAR-10's 32×32 RGB images:
//   Block 1: [B, 3,  32, 32] → [B, 32, 15, 15]
//   Block 2: [B, 32, 15, 15] → [B, 64,  6,  6]
//   Block 3: [B, 64,  6,  6] → [B, 128,  2,  2]
//   Flatten: [B, 512]
//   FC:      [B, 512] → [B, 256] → [B, num_classes]
#[derive(Module, Debug)]
pub struct Cnn<B: Backend> {
    conv1: Conv2d<B>,
    conv2: Conv2d<B>,
    conv3: Conv2d<B>,
    pool: MaxPool2d,
    fc1: Linear<B>,
    fc2: Linear<B>,
    relu: Relu,
    dropout: Dropout,
}

#[derive(Config, Debug)]
pub struct CnnConfig {
    num_classes: usize,
}

impl CnnConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Cnn<B> {
        Cnn {
            conv1: Conv2dConfig::new([3, 32], [3, 3]).init(device),
            conv2: Conv2dConfig::new([32, 64], [3, 3]).init(device),
            conv3: Conv2dConfig::new([64, 128], [3, 3]).init(device),
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            // 128 channels × 2 × 2 spatial = 512
            fc1: LinearConfig::new(128 * 2 * 2, 256).init(device),
            fc2: LinearConfig::new(256, self.num_classes).init(device),
            relu: Relu::new(),
            dropout: DropoutConfig::new(0.3).init(),
        }
    }
}

impl<B: Backend> Cnn<B> {
    // Input:  [B, 3, 32, 32]
    // Output: [B, num_classes]
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        // Block 1: [B, 3, 32, 32] → [B, 32, 15, 15]
        let x = self.relu.forward(self.conv1.forward(x));
        let x = self.pool.forward(x);

        // Block 2: [B, 32, 15, 15] → [B, 64, 6, 6]
        let x = self.relu.forward(self.conv2.forward(x));
        let x = self.pool.forward(x);

        // Block 3: [B, 64, 6, 6] → [B, 128, 2, 2]
        let x = self.relu.forward(self.conv3.forward(x));
        let x = self.pool.forward(x);

        // Flatten: [B, 128, 2, 2] → [B, 512]
        let [batch, channels, height, width] = x.dims();
        let x = x.reshape([batch, channels * height * width]);

        // FC: [B, 512] → [B, 256] → [B, num_classes]
        let x = self.dropout.forward(self.relu.forward(self.fc1.forward(x)));
        self.fc2.forward(x)
    }
}
