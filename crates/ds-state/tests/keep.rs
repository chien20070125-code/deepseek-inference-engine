//! The store of conversations with a folder of this PC. (With one at a worker: the tests of ds-engine's far.rs.)

use ds_state::page::fake::FakeCodec;
use ds_state::Keep;
use std::sync::Arc;

#[path = "common/keep.rs"]
mod rules;

macro_rules! rules {
    ($($name:ident)*) => { $(
        #[test]
        fn $name() {
            rules::$name(&|dir, identity, max| Keep::open(dir, identity, max, Arc::new(FakeCodec)));
        }
    )* };
}

rules! {
    conversations_come_back
    a_whole_state_is_kept_where_part_of_one_was
    pictures_come_back
    a_damaged_file_costs_only_what_goes_on_from_it
    another_identity_is_left_alone
    the_size_and_the_age_are_kept
    what_was_used_last_stays
    forget_deletes_the_store_and_nothing_else
}
