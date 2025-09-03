use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{Module, VarBuilder};
use candle_transformers::object_detection::{Bbox, non_maximum_suppression};
use clap::Parser;
use image::{DynamicImage, ImageBuffer};

mod darknet;

const NAMES: [&str; 80] = [
  "person",
  "bicycle",
  "car",
  "motorbike",
  "aeroplane",
  "bus",
  "train",
  "truck",
  "boat",
  "traffic light",
  "fire hydrant",
  "stop sign",
  "parking meter",
  "bench",
  "bird",
  "cat",
  "dog",
  "horse",
  "sheep",
  "cow",
  "elephant",
  "bear",
  "zebra",
  "giraffe",
  "backpack",
  "umbrella",
  "handbag",
  "tie",
  "suitcase",
  "frisbee",
  "skis",
  "snowboard",
  "sports ball",
  "kite",
  "baseball bat",
  "baseball glove",
  "skateboard",
  "surfboard",
  "tennis racket",
  "bottle",
  "wine glass",
  "cup",
  "fork",
  "knife",
  "spoon",
  "bowl",
  "banana",
  "apple",
  "sandwich",
  "orange",
  "broccoli",
  "carrot",
  "hot dog",
  "pizza",
  "donut",
  "cake",
  "chair",
  "sofa",
  "pottedplant",
  "bed",
  "diningtable",
  "toilet",
  "tvmonitor",
  "laptop",
  "mouse",
  "remote",
  "keyboard",
  "cell phone",
  "microwave",
  "oven",
  "toaster",
  "sink",
  "refrigerator",
  "book",
  "clock",
  "vase",
  "scissors",
  "teddy bear",
  "hair drier",
  "toothbrush",
];

// Assumes x1 <= x2 and y1 <= y2
pub fn draw_rect(
  img: &mut ImageBuffer<image::Rgb<u8>, Vec<u8>>,
  x1: u32,
  x2: u32,
  y1: u32,
  y2: u32,
) {
  for x in x1..=x2 {
    let pixel = img.get_pixel_mut(x, y1);
    *pixel = image::Rgb([255, 0, 0]);
    let pixel = img.get_pixel_mut(x, y2);
    *pixel = image::Rgb([255, 0, 0]);
  }
  for y in y1..=y2 {
    let pixel = img.get_pixel_mut(x1, y);
    *pixel = image::Rgb([255, 0, 0]);
    let pixel = img.get_pixel_mut(x2, y);
    *pixel = image::Rgb([255, 0, 0]);
  }
}

pub fn report(
  pred: &Tensor,
  img: DynamicImage,
  w: usize,
  h: usize,
  confidence_threshold: f32,
  nms_threshold: f32,
  legend_size: u32,
) -> Result<DynamicImage> {
  let pred = pred.to_device(&Device::Cpu)?;
  let (npreds, pred_size) = pred.dims2()?;
  let nclasses = pred_size - 5;
  // The bounding boxes grouped by (maximum) class index.
  let mut bboxes: Vec<Vec<Bbox<()>>> = (0..nclasses).map(|_| vec![]).collect();
  // Extract the bounding boxes for which confidence is above the threshold.
  for index in 0..npreds {
    let pred = Vec::<f32>::try_from(pred.get(index)?)?;
    let confidence = pred[4];
    if confidence > confidence_threshold {
      let mut class_index = 0;
      for i in 0..nclasses {
        if pred[5 + i] > pred[5 + class_index] {
          class_index = i
        }
      }
      if pred[class_index + 5] > 0. {
        let bbox = Bbox {
          xmin: pred[0] - pred[2] / 2.,
          ymin: pred[1] - pred[3] / 2.,
          xmax: pred[0] + pred[2] / 2.,
          ymax: pred[1] + pred[3] / 2.,
          confidence,
          data: (),
        };
        bboxes[class_index].push(bbox)
      }
    }
  }
  non_maximum_suppression(&mut bboxes, nms_threshold);
  // Annotate the original image and print boxes information.
  let (initial_h, initial_w) = (img.height(), img.width());
  let w_ratio = initial_w as f32 / w as f32;
  let h_ratio = initial_h as f32 / h as f32;
  let mut img = img.to_rgb8();
  let font = Vec::from(include_bytes!("../yolo/assets/roboto-mono-stripped.ttf") as &[u8]);
  let font = ab_glyph::FontRef::try_from_slice(&font).map_err(candle_core::Error::wrap)?;
  for (class_index, bboxes_for_class) in bboxes.iter().enumerate() {
    for b in bboxes_for_class.iter() {
      let xmin = (b.xmin * w_ratio) as i32;
      let ymin = (b.ymin * h_ratio) as i32;
      let dx = (b.xmax - b.xmin) * w_ratio;
      let dy = (b.ymax - b.ymin) * h_ratio;
      if dx >= 0. && dy >= 0. {
        imageproc::drawing::draw_hollow_rect_mut(
          &mut img,
          imageproc::rect::Rect::at(xmin, ymin).of_size(dx as u32, dy as u32),
          image::Rgb([255, 0, 0]),
        );
      }
      if legend_size > 0 {
        imageproc::drawing::draw_filled_rect_mut(
          &mut img,
          imageproc::rect::Rect::at(xmin, ymin).of_size(dx as u32, legend_size),
          image::Rgb([170, 0, 0]),
        );
        let legend = format!("{}   {:.0}%", NAMES[class_index], 100. * b.confidence);
        imageproc::drawing::draw_text_mut(
          &mut img,
          image::Rgb([255, 255, 255]),
          xmin,
          ymin,
          ab_glyph::PxScale {
            x: legend_size as f32 - 1.,
            y: legend_size as f32 - 1.,
          },
          &font,
          &legend,
        )
      }
    }
  }
  Ok(DynamicImage::ImageRgb8(img))
}

// Get author, version, and about information from Cargo.toml
// Disable long_about by setting it to None
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
  // Model weights
  #[arg(long)]
  model: Option<String>,

  #[arg(long)]
  config: Option<String>,

  images: Vec<String>,

  // threshold for confidence score
  #[arg(long, default_value_t = 0.5)]
  confidence_threshold: f32,

  // threshold for non-maximum suppression
  #[arg(long, default_value_t = 0.4)]
  nms_threshold: f32,

  #[arg(long, default_value_t = 14)]
  legend_size: u32,
}

/*
run like this:
cargo run -- --model xxx --config yyy --confidence-threshold 0.1 --nms-threshold 0.2 xxx.image yyy.image
*/
fn main() -> Result<()> {
  let args: Args = Args::parse();
  println!("{:?}", args);

  // Get model file path
  let model = args.model.expect("Model file path is required");
  let model = std::path::PathBuf::from(model);
  let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[model], DType::F32, &Device::Cpu)? };

  let darknet = darknet::parse_config(std::path::PathBuf::from(
    args.config.expect("Config file path is required"),
  ))?;
  let model = darknet.build_model(vb)?;

  for image_name in args.images.iter() {
    println!("Processing image: {}", image_name);
    let mut image_name = std::path::PathBuf::from(image_name);
    let net_width = darknet.width()?;
    let net_height = darknet.height()?;

    let original_image = image::ImageReader::open(&image_name)?
      .decode()
      .map_err(candle_core::Error::wrap)?;
    let image = {
      let data = original_image
        .resize_exact(
          net_width as u32,
          net_height as u32,
          image::imageops::FilterType::Nearest,
        )
        .to_rgb8()
        .into_raw();
      Tensor::from_vec(data, (net_width, net_height, 3), &Device::Cpu)?.permute((2, 0, 1))?
    };

    let image = (image.unsqueeze(0)?.to_dtype(DType::F32)? * (1.0 / 255.0))?;

    let predictions = model.forward(&image)?.squeeze(0)?;
    println!("generated predictions {predictions:?}");
    let image = report(
      &predictions,
      original_image,
      net_width,
      net_height,
      args.confidence_threshold,
      args.nms_threshold,
      args.legend_size,
    )?;
    image_name.set_extension("pp.jpg");
    println!("writing {image_name:?}");
    image.save(image_name)?
  }

  Ok(())
}
