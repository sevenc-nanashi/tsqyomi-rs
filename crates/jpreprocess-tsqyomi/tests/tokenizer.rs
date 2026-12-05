use std::{error::Error, sync::Arc};

use jpreprocess::JPreprocess;
use jpreprocess_tsqyomi::TsqyomiTokenizer;
use lindera_segmenter::{mode::Mode, segmenter::Segmenter};
use tsqyomi::Tsqyomi;

#[test]
fn candidate_graph_preserves_lindera_costs_and_feeds_jpreprocess() -> Result<(), Box<dyn Error>> {
    use std::collections::BTreeMap;

    use lindera_dictionary::{
        builder::user_dictionary::UserDictionaryBuilderOptions,
        dictionary::{
            character_definition::{CharacterDefinition, LookupTable},
            connection_cost_matrix::ConnectionCostMatrix,
            metadata::Metadata,
            prefix_dictionary::PrefixDictionary,
            unknown_dictionary::UnknownDictionary,
            Dictionary,
        },
        viterbi::{LexType, WordEntry, WordId},
    };

    let records = [
        ("人気", -10_i16, 1_u16, 1_u16, "ニンキ"),
        ("人気", -5, 1, 0, "ヒトケ"),
        ("店", -20, 0, 0, "ミセ"),
    ];
    let mut entries = BTreeMap::<String, Vec<_>>::new();
    let (mut values, mut words_index, mut words) = (Vec::new(), Vec::new(), Vec::new());
    for (id, (surface, cost, left_id, right_id, pron)) in records.into_iter().enumerate() {
        let id = id as u32;
        entries
            .entry(surface.to_owned())
            .or_default()
            .push(WordEntry::new(
                WordId::new(LexType::System, id),
                cost,
                left_id,
                right_id,
            ));
        values.extend(id.to_le_bytes());
        values.extend(cost.to_le_bytes());
        values.extend(left_id.to_le_bytes());
        values.extend(right_id.to_le_bytes());
        let details = [
            "名詞",
            "一般",
            "*",
            "*",
            "*",
            "*",
            surface,
            pron,
            pron,
            if surface == "店" { "0/2" } else { "0/3" },
            "*",
            "*",
        ]
        .join("\0");
        words_index.extend((words.len() as u32).to_le_bytes());
        words.extend((details.len() as u32).to_le_bytes());
        words.extend(details.bytes());
    }
    let (trie, trie_index) = PrefixDictionary::serialize_trie(&entries)?;
    let dictionary = Dictionary {
        prefix_dictionary: Arc::new(PrefixDictionary::load(
            trie,
            trie_index,
            values,
            words_index,
            words,
        )?),
        connection_cost_matrix: Arc::new(ConnectionCostMatrix::load(vec![
            2, 0, 2, 0, 0, 0, 5, 0, 7, 0, 11, 0,
        ])?),
        character_definition: Arc::new(CharacterDefinition::new(
            Vec::new(),
            Vec::new(),
            LookupTable::from_fn(vec![0], &|_, _| {}),
        )),
        unknown_dictionary: Arc::new(UnknownDictionary {
            category_references: Vec::new(),
            costs: Vec::new(),
            words_idx_data: Vec::new(),
            words_data: Vec::new(),
        }),
        metadata: Arc::new(Metadata::default()),
    };
    let user = UserDictionaryBuilderOptions::default()
        .builder()
        .build_from_reader(
            "人気,1,1,-80,名詞,一般,*,*,*,*,人気,ニンキ,ニンキ,0/3,*,*\n".as_bytes(),
        )?;
    let tokenizer = TsqyomiTokenizer::new(
        Segmenter::new(Mode::Normal, dictionary, Some(user)),
        Arc::new(Tsqyomi::load()?),
    )
    .with_userdic_reading_protection(true);
    let text = "人気店";
    let analysis = tokenizer.analyze_candidates(text, &[(0, 2), (2, 3)])?;
    assert_eq!(analysis.features.len(), 2);
    assert_eq!(analysis.nodes.len(), 4);
    let user = analysis
        .nodes
        .iter()
        .find(|node| node.is_reading_protected)
        .unwrap();
    assert_eq!(
        (user.char_span, user.dictionary_index, user.word_cost),
        ((0, 2), 1, -80)
    );
    let path = analysis
        .paths
        .iter()
        .find(|path| path.node_ids == [user.node_id])
        .unwrap();
    assert_eq!(
        (
            path.left_boundary_cost,
            path.right_boundary_cost,
            path.right_link_cost,
            path.boundary_cost
        ),
        (-75, 7, -13, -68)
    );
    assert!(analysis
        .connections
        .iter()
        .any(|edge| edge.left_node_id == user.node_id && edge.cost == -13));
    let frontend = JPreprocess::from_tokenizer(tokenizer.with_userdic_reading_protection(false));
    assert!(!frontend.run_frontend(text)?.is_empty());
    Ok(())
}
