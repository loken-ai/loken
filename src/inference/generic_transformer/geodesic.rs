//! The geodesic residual update of the Olala model's blocks.
//!
//! A row of the residual `x` and the sublayer's output `g` are mixed by turning `x` along the
//! part of `g` that points off `x`'s own direction, by an arc whose turn the layer sets.
//! The math is the reference's `OlalaGeodesicNorm.forward`, over the last dimension of each row.

use crate::tensor::{Result, Tensor};

/// The reference's floor under `sum(x*x)`, so a zero row still divides.
const SUM_FLOOR: f32 = 1e-12;
/// The reference's floor under the gradient's length, so its unit direction is defined.
const TANGENT_FLOOR: f32 = 1e-8;
/// The reference's floor under the residual's radius, so the arc has a radius to turn through.
const RADIUS_FLOOR: f32 = 1e-6;
/// The reference's cap on the arc's turn, in radians: pi/4.
const MAX_THETA: f32 = std::f32::consts::FRAC_PI_4;

/// The turns of a block whose residual is updated along its sphere instead of added to.
#[derive(Clone, Copy, Debug)]
pub struct GeodesicResidual {
    /// The scale and bias of the turn the mixer's output gives.
    pub mixer: (f32, f32),
    /// The scale and bias of the turn the feed-forward's output gives.
    pub mlp: (f32, f32),
    /// The block's index: every turn is divided over `layer + 1`.
    pub layer: usize,
}

impl GeodesicResidual {
    /// The residual `x` turned by the mixer's output `g`.
    pub fn after_mixer(&self, x: &Tensor, g: &Tensor) -> Result<Tensor> {
        let (scale, bias) = self.mixer;
        geodesic_update(x, &g.to_dtype(x.dtype())?, scale, bias, self.layer)
    }

    /// The residual `x` turned by the feed-forward's output `g`.
    pub fn after_mlp(&self, x: &Tensor, g: &Tensor) -> Result<Tensor> {
        let (scale, bias) = self.mlp;
        geodesic_update(x, &g.to_dtype(x.dtype())?, scale, bias, self.layer)
    }
}

/// The geodesic update of a residual `x` by a sublayer's output `g`.
/// The layer's `scale` and `bias` set its turn, divided over the depth `layer + 1`.
pub(crate) fn geodesic_update(
    x: &Tensor,
    g: &Tensor,
    scale: f32,
    bias: f32,
    layer: usize,
) -> Result<Tensor> {
    let last = crate::tensor::D::Minus1;
    // A value of each row's shape, set to `v`.
    let floor = |t: &Tensor, v: f32| Tensor::full(v, t.dims(), &t.device());
    // sum(x*x) over the row, floored so a zero row still divides.
    let x_sq = x.sqr()?.sum_keepdim(last)?;
    let x_sq = x_sq.maximum(&floor(&x_sq, SUM_FLOOR)?)?;
    // The part of g that runs along x.
    let proj = (x * g)?.sum_keepdim(last)?.broadcast_div(&x_sq)?;
    // The part of g off x's own direction.
    let grad = (g - proj.broadcast_mul(x)?)?;
    // Its length, kept off zero, and its unit direction.
    let t = grad.sqr()?.sum_keepdim(last)?.sqrt()?;
    let t = t.maximum(&floor(&t, TANGENT_FLOOR)?)?;
    let unit = grad.broadcast_div(&t)?;
    // The residual's radius, floored so the arc has one.
    let r = x.sqr()?.sum_keepdim(last)?.sqrt()?;
    let r = r.maximum(&floor(&r, RADIUS_FLOOR)?)?;
    // The turn, capped, then set by the layer's scale and bias over its depth and capped again.
    let theta = t.broadcast_div(&r)?;
    let theta = theta.minimum(&floor(&theta, MAX_THETA)?)?;
    let theta = theta
        .affine(scale, bias)?
        .affine(1.0 / (layer + 1) as f32, 0.0)?;
    let theta = theta.minimum(&floor(&theta, MAX_THETA)?)?;
    // The residual turned along the gradient by that angle, on its own sphere.
    let along = x.broadcast_mul(&theta.cos()?)?;
    let off = unit.broadcast_mul(&r.broadcast_mul(&theta.sin()?)?)?;
    along + off
}

#[cfg(test)]
mod tests {
    use super::geodesic_update;
    use crate::tensor::{Device, Tensor};

    // The reference's rows, seeded torch 0: x and g of shape [3, 8], and the outputs of the
    // reference's math for the two settings the test checks.
    const X: [f32; 24] = [
        -1.125_839_829_444_885_3,
        -1.152_360_200_881_958,
        -0.250_578_582_286_834_7,
        -0.433_878_809_213_638_3,
        0.848_710_358_142_852_8,
        0.692_009_150_981_903_1,
        -0.316_012_769_937_515_26,
        -2.115_219_354_629_516_6,
        0.468_096_405_267_715_45,
        -0.157_712_444_663_047_8,
        1.443_660_140_037_536_6,
        0.266_049_414_873_123_17,
        0.166_455_343_365_669_25,
        0.874_381_840_229_034_4,
        -0.143_473_848_700_523_38,
        -0.111_609_332_263_469_7,
        0.931_826_591_491_699_2,
        1.259_009_242_057_800_3,
        2.004_980_564_117_431_6,
        0.053_736_902_773_380_28,
        0.618_056_654_930_114_7,
        -0.412_802_219_390_869_14,
        -0.841_064_810_752_868_7,
        -2.316_041_946_411_133,
    ];
    const G: [f32; 24] = [
        -0.215_863_257_646_560_67,
        -0.742_548_167_705_535_9,
        0.562_721_371_650_695_8,
        0.259_627_401_828_765_87,
        -0.173_960_998_654_365_54,
        -0.678_746_223_449_707,
        0.938_260_734_081_268_3,
        0.488_869_816_064_834_6,
        -0.569_248_080_253_601_1,
        0.919_971_406_459_808_3,
        1.110_816_121_101_379_4,
        1.289_874_076_843_261_7,
        -1.478_173_971_176_147_5,
        2.567_232_847_213_745,
        -0.473_119_795_322_418_2,
        0.335_550_755_262_374_9,
        -1.629_325_985_908_508_3,
        -0.549_743_652_343_75,
        -0.479_834_258_556_366,
        -0.499_681_532_382_965_1,
        -1.066_980_361_938_476_6,
        1.114_939_570_426_941,
        -0.140_671_432_018_28,
        0.805_753_588_676_452_6,
    ];
    const OUT_SCALE1_BIAS0_LAYER2: [f32; 24] = [
        -1.227_439_045_906_067,
        -1.429_305_195_808_410_6,
        -0.070_673_286_914_825_44,
        -0.359_361_737_966_537_5,
        0.813_661_098_480_224_6,
        0.485_404_014_587_402_34,
        -0.013_330_787_420_272_827,
        -2.009_526_729_583_740_2,
        0.285_996_794_700_622_56,
        0.014_972_001_314_163_208,
        1.320_293_664_932_251,
        0.409_224_629_402_160_64,
        -0.093_348_041_176_795_96,
        1.089_303_255_081_176_8,
        -0.186_670_243_740_081_8,
        -0.037_639_953_196_048_74,
        0.520_142_197_608_947_8,
        1.250_473_380_088_806_2,
        2.122_581_243_515_014_6,
        -0.104_542_568_325_996_4,
        0.349_543_154_239_654_54,
        -0.100_057_303_905_487_06,
        -1.003_790_497_779_846_2,
        -2.368_497_371_673_584,
    ];
    const OUT_SCALE05_BIAS01_LAYER0: [f32; 24] = [
        -1.292_955_636_978_149_4,
        -1.674_044_370_651_245_1,
        0.122_797_772_288_322_45,
        -0.267_832_398_414_611_8,
        0.748_359_858_989_715_6,
        0.249_266_982_078_552_25,
        0.308_530_956_506_729_1,
        -1.827_936_887_741_088_9,
        0.108_773_440_122_604_37,
        0.166_814_908_385_276_8,
        1.136_391_758_918_762_2,
        0.512_633_323_669_433_6,
        -0.317_781_984_806_060_8,
        1.217_612_504_959_106_4,
        -0.214_287_176_728_248_6,
        0.029_898_352_921_009_064,
        0.063_702_940_940_856_93,
        1.198_547_601_699_829,
        2.175_174_474_716_186_5,
        -0.269_598_364_830_017_1,
        0.051_486_670_970_916_75,
        0.236_579_477_787_017_82,
        -1.142_782_330_513_000_5,
        -2.343_259_811_401_367,
    ];

    /// Each output row must match the reference within `1e-5`.
    fn within(got: &[f32], want: [f32; 24]) -> bool {
        got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-5)
    }

    #[test]
    fn the_update_matches_the_reference() {
        let x = Tensor::from_vec(X.to_vec(), (3, 8), &Device::Cpu).unwrap();
        let g = Tensor::from_vec(G.to_vec(), (3, 8), &Device::Cpu).unwrap();
        let got = geodesic_update(&x, &g, 1.0, 0.0, 2)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(within(&got, OUT_SCALE1_BIAS0_LAYER2));
    }

    #[test]
    fn a_scaled_update_at_the_first_layer_matches_the_reference() {
        let x = Tensor::from_vec(X.to_vec(), (3, 8), &Device::Cpu).unwrap();
        let g = Tensor::from_vec(G.to_vec(), (3, 8), &Device::Cpu).unwrap();
        let got = geodesic_update(&x, &g, 0.5, 0.1, 0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(within(&got, OUT_SCALE05_BIAS01_LAYER0));
    }
}
