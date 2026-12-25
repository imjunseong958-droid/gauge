//! An underline drawn for the whole style moves with `baseline_shift`, as one drawn for a styled
//! run does.
use gauge_text::{layout, layout_rich, ParagraphStyle, StyleRun, TextStyle};

const TEXT: &str = "Hi";

/// The top edge of the first underline of [`TEXT`] set at `baseline_shift`: laid out with the
/// style as the base style, and with the style as a run over the whole text.
fn underline_tops(baseline_shift: f32) -> [f32; 2] {
    let underlined = TextStyle {
        size: 100.0,
        underline: true,
        baseline_shift,
        ..TextStyle::default()
    };
    let paragraph = ParagraphStyle::default();
    let whole = StyleRun {
        range: 0..TEXT.len(),
        style: underlined.clone(),
    };
    let base_style = layout(TEXT, &underlined, &paragraph);
    let as_run = layout_rich(TEXT, &underlined, &[whole], &paragraph);
    [base_style.underlines[0][1], as_run.underlines[0][1]]
}

#[test]
fn whole_style_underline_follows_baseline_shift() {
    let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
    let [plain_at_rest, rich_at_rest] = underline_tops(0.0);
    for shift in [40.0, -40.0] {
        let [plain, rich] = underline_tops(shift);
        assert!(
            close(plain, rich),
            "plain {plain} vs rich {rich} at shift {shift}"
        );
        // Raising the baseline (positive shift) moves the underline up, to smaller y.
        assert!(
            close(plain, plain_at_rest - shift),
            "plain underline y {plain} should move with shift {shift}"
        );
        assert!(
            close(rich, rich_at_rest - shift),
            "rich underline y {rich} should move with shift {shift}"
        );
    }
}
