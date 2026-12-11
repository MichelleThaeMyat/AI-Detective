"""Turn the original AwA2 attributes into questions a player can answer."""
# Group attributes that share the same grammar. The keys remain the dataset labels.
QUESTIONS = {}
for pattern, phrases in [
    ("Is your animal {}?", {
        **{word: word for word in "furry hairless big small lean fast slow strong weak active inactive nocturnal fierce timid solitary".split()},
        "bulbous": "round-bodied", "smelly": "known for a strong smell", "muscle": "muscular",
        "agility": "agile", "smart": "known for its intelligence", "domestic": "a domesticated animal"}),
    ("Does your animal have {}?", {
        **{word: word for word in "patches spots stripes flippers hands hooves paws horns claws tusks".split()},
        "toughskin": "tough skin", "pads": "pads on its feet", "longleg": "long legs",
        "longneck": "a long neck", "tail": "a tail", "chewteeth": "teeth for grinding food",
        "meatteeth": "teeth for cutting meat", "buckteeth": "prominent front teeth",
        "strainteeth": "a filter for straining food from water"}),
    ("Does your animal {}?", {
        "flys": "fly", "hops": "hop", "swims": "swim", "tunnels": "dig tunnels",
        "walks": "walk on land", "bipedal": "walk on two legs", "quadrapedal": "walk on four legs",
        "hibernate": "hibernate", "forager": "forage for food", "grazer": "graze",
        "hunter": "hunt other animals", "scavenger": "feed on carrion", "skimmer": "skim food from the water",
        "stalker": "stalk its prey", "group": "usually live in groups", "nestspot": "use a nesting site",
        "newworld": "occur naturally in the Americas", "oldworld": "occur naturally in Africa, Asia or Europe"}),
    ("Does your animal eat {}?", {word: word for word in "fish meat plankton vegetation insects".split()}),
    ("Does your animal typically live {}?", {
        "arctic":"in the Arctic","coastal":"near the coast","desert":"in deserts","bush":"in bushland",
        "plains":"on open plains","forest":"in forests","fields":"in fields","jungle":"in jungles",
        "mountains":"in mountains","ocean":"in the ocean","ground":"on the ground",
        "water":"in water","tree":"in trees","cave":"in caves"}),
    ("Does your animal have any {} coloring?", {word: word for word in "black white blue brown gray orange red yellow".split()}),
]:
    QUESTIONS.update({key: pattern.format(value) for key, value in phrases.items()})
