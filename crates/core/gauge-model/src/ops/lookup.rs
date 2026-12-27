//! Lookup and ID-reservation helpers for project operations.

use super::{fail, Editor, Outcome};
use crate::id::Id;

impl Editor<'_> {
    pub(super) fn sequence(&self, id: &Id) -> Outcome<usize> {
        self.project
            .sequence_index(id.as_str())
            .ok_or_else(|| fail("ref.missing", format!("no sequence `{id}`")))
    }

    pub(super) fn claim(&mut self, id: &Id) -> Outcome {
        if self.ids.is_retired(id.as_str()) {
            Err(fail(
                "id.retired",
                format!("`{id}` named something that was deleted; ids are never reused"),
            ))
        } else if self.ids.reserve(id) {
            Ok(())
        } else {
            Err(fail("id.taken", format!("`{id}` is already used")))
        }
    }
}
