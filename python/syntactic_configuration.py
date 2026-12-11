"""
Classifies how two nouns in a PROIEL sentence are connected in the dependency tree, and derives a suggested semantic
relation from that configuration and the WordNet relation. All rules are listed here explicitly so that every
discarded or relabelled annotation candidate can be traced back to one of them.
"""


class Token:
    def __init__(self, token_id: int, form: str, lemma: str, head_id: int, dependency_relation: str,
                 part_of_speech: str = ""):
        self.token_id: int = token_id
        self.form: str = form
        self.lemma: str = lemma
        self.head_id: int = head_id
        self.part_of_speech: str = part_of_speech
        # subtypes like obj:dir are reduced to their main type
        self.dependency_relation: str = dependency_relation.split(":")[0]


class Configuration:
    coordination: str = "coordination"  # caelum et terra; pater et mater
    coordination_with_other: str = "coordination_with_other"  # X et alii / ceteri / reliqui Y
    apposition: str = "apposition"  # urbs Roma; Caesar imperator
    predication: str = "predication"  # X est Y; vocat eum Dominum
    attribute: str = "attribute"  # nomen Domini; Spiritus Domini (genitive or other nominal modifier)
    same_predicate: str = "same_predicate"  # both nouns are dependents of the same word, e.g. subject and object
    indirect: str = "indirect"  # two steps apart in another way
    distant: str = "distant"  # three or more steps apart


# Configurations that provide no evidence for a paradigmatic relation in this sentence, and why
discard_reason_by_configuration: dict[str, str] = {
    Configuration.attribute: "nominal modifier: usually a syntagmatic relation (possession, part, origin); "
                             "exception: genitivus explicativus (arbor fici)",
    Configuration.same_predicate: "different roles of the same predicate: syntagmatic relation",
    Configuration.indirect: "no direct syntactic link",
    Configuration.distant: "no direct syntactic link",
}

other_lemmata: set[str] = {"alius", "ceterus", "reliquus"}


def get_ancestor_ids(token_id: int, tokens_by_id: dict[int, Token]) -> list[int]:
    ancestor_ids: list[int] = [token_id]
    while tokens_by_id[ancestor_ids[-1]].head_id != 0:
        ancestor_ids.append(tokens_by_id[ancestor_ids[-1]].head_id)
    return ancestor_ids


def get_dependency_path(first_id: int, second_id: int, tokens_by_id: dict[int, Token]) -> tuple[list[str], list[str], int]:
    """ Returns the relations from each token up to their lowest common ancestor, and that ancestor's ID. """
    first_ancestor_ids: list[int] = get_ancestor_ids(first_id, tokens_by_id)
    second_ancestor_ids: list[int] = get_ancestor_ids(second_id, tokens_by_id)
    common_ancestor_id: int = next(ancestor_id for ancestor_id in first_ancestor_ids if ancestor_id in second_ancestor_ids)
    first_relations: list[str] = [tokens_by_id[ancestor_id].dependency_relation for ancestor_id in
                                  first_ancestor_ids[:first_ancestor_ids.index(common_ancestor_id)]]
    second_relations: list[str] = [tokens_by_id[ancestor_id].dependency_relation for ancestor_id in
                                   second_ancestor_ids[:second_ancestor_ids.index(common_ancestor_id)]]
    return first_relations, second_relations, common_ancestor_id


def has_dependent(head_id: int, tokens: list[Token], dependency_relation: str = "", lemmata: set[str] = None) -> bool:
    return any(token.head_id == head_id and (not dependency_relation or token.dependency_relation == dependency_relation)
               and (lemmata is None or token.lemma in lemmata) for token in tokens)


def classify_configuration(first_id: int, second_id: int, tokens: list[Token]) -> tuple[str, str]:
    """ Returns (configuration, dependency path as text, e.g. 'conj' or 'nsubj<cop>xcomp'). """
    tokens_by_id: dict[int, Token] = {token.token_id: token for token in tokens}
    first_relations, second_relations, common_ancestor_id = get_dependency_path(first_id, second_id, tokens_by_id)
    path_text: str = "+".join(first_relations) + ">" + "+".join(second_relations)
    all_relations: list[str] = first_relations + second_relations
    if len(all_relations) == 1:
        relation: str = all_relations[0]
        dependent_id: int = first_id if first_relations else second_id
        if relation == "conj":
            return (Configuration.coordination_with_other if has_dependent(dependent_id, tokens, lemmata=other_lemmata)
                    else Configuration.coordination), path_text
        if relation == "appos":
            return Configuration.apposition, path_text
        if relation == "xcomp" or (relation == "nsubj" and has_dependent(common_ancestor_id, tokens, "cop")):
            return Configuration.predication, path_text
        if relation == "nmod":
            return Configuration.attribute, path_text
        return Configuration.indirect, path_text
    if len(all_relations) == 2 and first_relations and second_relations:
        relation_pair: set[str] = {first_relations[0], second_relations[0]}
        # both nouns are conjuncts of a third one (e.g. the first and third item of a list)
        if relation_pair == {"conj"}:
            return Configuration.coordination, path_text
        if relation_pair == {"nsubj", "xcomp"} or (
                "nsubj" in relation_pair and has_dependent(common_ancestor_id, tokens, "cop")):
            return Configuration.predication, path_text
        if "appos" in relation_pair:
            return Configuration.apposition, path_text
        return Configuration.same_predicate, path_text
    if len(all_relations) == 2:
        return Configuration.indirect, path_text
    return Configuration.distant, path_text


def find_closest_tokens(first_lemmata: set[str], second_lemmata: set[str], tokens: list[Token]) -> tuple[int, int] | None:
    """ If a lemma occurs several times in the sentence, use the two tokens that are closest in the dependency tree. """
    tokens_by_id: dict[int, Token] = {token.token_id: token for token in tokens}
    first_ids: list[int] = [token.token_id for token in tokens if token.lemma in first_lemmata]
    second_ids: list[int] = [token.token_id for token in tokens if token.lemma in second_lemmata]
    closest_ids: tuple[int, int] | None = None
    closest_distance: int = 10 ** 6
    for first_id in first_ids:
        for second_id in second_ids:
            first_relations, second_relations, _ = get_dependency_path(first_id, second_id, tokens_by_id)
            if len(first_relations) + len(second_relations) < closest_distance:
                closest_distance = len(first_relations) + len(second_relations)
                closest_ids = (first_id, second_id)
    return closest_ids


def suggest_relation(wordnet_relation: str, configuration: str) -> tuple[str, str]:
    """ Returns (suggested relation, rule that produced it). For hypernymy, the first noun is the hyponym. """
    if configuration == Configuration.coordination_with_other and wordnet_relation == "hypernymy":
        return "hypernymy", "'X and other Y' supports hypernymy"
    if configuration in (Configuration.coordination, Configuration.coordination_with_other):
        if wordnet_relation == "hypernymy":
            # Cruse's test: 'Xs and Ys' is odd if X is a kind of Y, so coordinated nouns are rather co-hyponyms
            return "co-hyponymy", "coordination of hyponym and hypernym is odd, so rather co-hyponyms"
        return wordnet_relation, "coordination fits " + wordnet_relation
    if configuration in (Configuration.apposition, Configuration.predication):
        if wordnet_relation == "co-hyponymy":
            # both nouns refer to the same entity, which incompatible co-hyponyms (pater, mater) cannot do,
            # but compatible ones can (Melchisedech rex et sacerdos), as can hyponym and hypernym
            return "compatible co-hyponymy or hypernymy", configuration + " makes both nouns refer to the same entity"
        return wordnet_relation, configuration + " fits " + wordnet_relation
    return wordnet_relation, "no rule"
