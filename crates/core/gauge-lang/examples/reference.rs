//! Print the agent language reference: `cargo run -p gauge-lang --example reference`.

fn main() {
    print!("{}", gauge_lang::reference(gauge_model::Catalog::builtin()));
}
