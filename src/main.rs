mod data;
mod model;
mod train;

use burn::backend::{Autodiff, Wgpu};
use burn::backend::wgpu::WgpuDevice;
use clap::{Parser, Subcommand};

// Concrete backend types used throughout the program.
// Wgpu targets the Metal GPU on Apple Silicon; Autodiff wraps it for training.
type Backend = Wgpu;
type TrainingBackend = Autodiff<Wgpu>;

#[derive(Parser)]
#[command(name = "cifarcnn", about = "CIFAR-10 image classifier using a CNN")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train the CNN on CIFAR-10 and save the model
    Train {
        /// Directory to save model checkpoints and config
        #[arg(long, default_value = "artifacts")]
        artifact_dir: String,
    },
    /// Run inference on a single image
    Predict {
        /// Path to the image file to classify
        #[arg(long)]
        image: String,
        /// Directory where the trained model was saved
        #[arg(long, default_value = "artifacts")]
        artifact_dir: String,
    },
}

fn main() {
    let cli = Cli::parse();

    // WgpuDevice::default() selects the best available GPU.
    // On an M4 Mac this resolves to the Metal GPU automatically.
    let device = WgpuDevice::default();

    match cli.command {
        Command::Train { artifact_dir } => {
            train::train::<TrainingBackend>(&artifact_dir, device);
        }
        Command::Predict { image, artifact_dir } => {
            todo!("inference not implemented yet — image={image}, dir={artifact_dir}");
        }
    }
}
