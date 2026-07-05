use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BevPoint {
    pub x_m: f64,
    pub y_m: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayTrack {
    pub frame_index: usize,
    pub track_id: usize,
    #[serde(rename = "class")]
    pub class_name: String,
    pub confidence: f64,
    pub bbox: Vec<f64>,
    pub distance_m: Option<f64>,
    pub bev: BevPoint,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_bev_point() {
        let point = BevPoint {
            x_m: 1.5,
            y_m: 22.0,
        };
        let encoded = serde_json::to_string(&point).expect("serialize");
        let decoded: BevPoint = serde_json::from_str(&encoded).expect("deserialize");
        assert_eq!(decoded, point);
    }
}
