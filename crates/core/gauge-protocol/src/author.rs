//! Who staged a proposal.

use crate::named::named;
use crate::{ErrorCode, RuntimeError};
use serde::{Deserialize, Serialize};

named! {
    /// What stages a proposal. gauged takes one by these four alone ([`Author::validate`]).
    pub enum AuthorKind {
        /// Gauge's own agent.
        Gauge = "gauge",
        /// An agent that reached Gauge over MCP.
        Mcp = "mcp",
        Person = "person",
        /// Gauge's QC pass.
        Qc = "qc",
    }
}

const MAX_NAME_BYTES: usize = 256;

/// Who wrote a proposal: `kind` is `gauge`, `mcp`, `person` or `qc`; `id` is a
/// person's email or an agent's client id; `role` is shown beside the name
/// (`MCP · via Gauge`). `session` is the connection that staged it, which no client names:
/// what an agent's own proposals are told by, never `name` or `id`, which a client gives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Author {
    pub kind: AuthorKind,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
}

impl Default for Author {
    /// Gauge's own agent ([`Author::gauge`]).
    fn default() -> Self {
        Self::gauge()
    }
}

impl Author {
    pub fn new(kind: AuthorKind, name: impl Into<String>) -> Self {
        Self {
            kind,
            name: name.into(),
            id: None,
            role: None,
            session: None,
        }
    }

    /// Gauge's own agent.
    pub fn gauge() -> Self {
        Self::new(AuthorKind::Gauge, "Gauge")
    }

    /// The person whose project it is: what they stage themselves, and a proposal kept from
    /// before proposals said who made them.
    pub fn person() -> Self {
        Self::new(AuthorKind::Person, "You")
    }

    /// Whether gauged takes it: a kind it knows, and a name, id and role of a length it keeps.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        let invalid = |message: &str| RuntimeError::new(ErrorCode::InvalidAuthor, message);
        if matches!(self.kind, AuthorKind::Other(_)) {
            return Err(invalid("author kind must be gauge, mcp, person, or qc"));
        }
        if self.name.trim().is_empty() || self.name.len() > MAX_NAME_BYTES {
            return Err(invalid("author name must be 1 to 256 bytes"));
        }
        for text in [&self.id, &self.role, &self.session].into_iter().flatten() {
            if text.len() > MAX_NAME_BYTES {
                return Err(invalid("author id and role must be at most 256 bytes"));
            }
        }
        Ok(())
    }
}
