## Unbedingt notwendig
- Ablation: DEFAULTS ein- und ausschaltbar
- '### Example entities without an anchor' in der Ankerstufe keine klare Aussage, warum keine Anker trotz Kandidaten
- Examples bei Ensemble Evaluation (candidates) sollten eine eigene Subsection sein... Vielleicht stärkere Strata zuerst

## Optimierungsideen
- "Default canon checked: ..." in Profiling.roles: Als Liste statt Textblock 
- CandidateTask für große KGs pro Gruppe?
- compare_to wieder aufnehmen
- Funktion für Judges: EntityContext für beliebige Entität aufrufen
- Erinnerung, dass LLM mehrere Tools pro Runde nutzen kann, wenn es viele Runden lang immer nur einen Tool Call tätigt?
- ProfileSpaceTask: In YAML neben space auch angeben: veränderbar oder nicht.
- max_steps mit KG-Größen anpassen

## Optimierungsideen aus Probeläufen
### Profiling:
- Roles: 
    - Präfixierte Prädikate in PredicatePattern korrekt behandeln!
- Strukturrollen, die über Blank Nodes gehen, zusätzlich ein Beispielpaar zeigen, das das Modell bestätigen muss / Strukturrollen möglichst Default + berechnen
- Shortcut für Profilierung bei standartisierten KGs:
    - Space: Präfix bis einschließlich # bzw. letztem / der deklarierten Entitäten statt nur des Hosts. owl:Ontology-Knoten aus dem Space ausschließen.
    - Partitionen: class/instance konkurrieren nicht, wenn kein Punning vorliegt.
    - Namen und Annotationen: Synonyme über einen Zwischenknoten: oboInOwl:has*Synonym → Knoten → rdfs:label. Weitere Synonym-Prädikate: oboInOwl:hasBroadSynonym, oboInOwl:hasNarrowSynonym (getrennt von den exakten Synonymen), skos:hiddenLabel. Weitere Namens-Prädikate: dc:title, dcterms:title, foaf:name, schema:name. Eigene Annotationsproperties mit rdfs:subPropertyOf eines bekannten Prädikats in dessen Rolle übernehmen.
    - Struktur: subclass_of: Union-Glieder ⊑ Klasse aus owl:equivalentClass/owl:unionOf. subclass_of: Klasse ⊑ benannte Konjunkte aus owl:equivalentClass/owl:intersectionOf und aus rdfs:subClassOf/owl:intersectionOf. same_as: nur IRI-Objekte (FILTER(isIRI(?o))). inverse_of: owl:inverseOf, symmetrisch. domain: rdfs:domain, IRI-Objekte und Union-Glieder. range: rdfs:range, IRI-Objekte und Union-Glieder, ohne xsd-Typen. disjoint_with ergänzen um:owl:AllDisjointClasses (paarweise): owl:disjointUnionOf (Glieder paarweise); owl:complementOf in owl:equivalentClass/owl:intersectionOf. existential_restriction: auch unter owl:equivalentClass und innerhalb von owl:intersectionOf. restriction_on_property: Klasse → Property aus beliebigen Restriktionen (onProperty, auch Kardinalitäten).
    - Abdeckungsprüfung (Schnellweg): Prüfen, ob jede Entität im Space eine OWL-Art hat und kein Punning vorliegt. Rest = Prädikate an Entitäten im Space, die keine Default-Rolle abdeckt. Ist er leer, entfällt die LLM-Profilierung; sonst bekommt das LLM nur den Rest.

- Kandidatenstrategie: TF-IDF: Stopwortentfernung mit Sprachangabe als Option
- Präfixe in describe_profile kürzen: Auf KgManager zugreifen (Setup muss davor gelaufen sein) oder eigene Funktionalität für gekürzte Präfixe umsetzen...


## Komische Stellen in Prompts:
- Profiling common: "inverse_of is only for two relations that cannot be expressed as one"; " Before you state a number that compares entities (e.g. how many names collide), exclude the entity itself and helper nodes (e.g. nodes that hold the synonyms or values of the entity) from the comparison, and check the count with a second query."


## Abbruchpläne Kandidatenstrata
Frage: Welche Kandidaten-Strata lassen wir die Richter beurteilen, und wann hören wir mit einem Stratum auf? Lieber zu früh aufhören als zu spät, denn das spart Kosten und vermeidet falsche Paare. Was verpasst wird, kann die nächste Kandidatenrunde gezielter suchen.

Grundbegriffe:
- Trefferquote: der Anteil der beurteilten Einheiten, bei denen der Richter einen Partner setzt.
- Fehlalarmrate: wie oft der Richter einen Partner setzt, obwohl es keinen gibt.

1. **Eine Rangfolge für alle Strata, ein gemeinsamer Abbruch.**
   - Idee: Die Strata werden von stark nach schwach abgearbeitet. Liefert ein Abschnitt kaum noch Treffer, ist für alle restlichen Schluss.
   - Varianten der Rangfolge: Codes vor Namen vor Synonymen, Schlüsseltreffer vor Vektor vor Nachbarn, gelernte Gewichte (Fellegi–Sunter).
   - Problem: Das Ergebnis hängt stark von der Rangfolge ab. Ein schwaches Stratum mittendrin beendet alles, was danach kommt, mit Verlusten von 22 bis 153 Gold-Paaren in Runde 2.
2. **Abbruch pro Stratum.**
   - Idee: Jedes Stratum wird für sich in zufälliger Reihenfolge beurteilt und hört auf, sobald seine eigene Trefferquote zu niedrig ist.
   - Vorteil: Die Rangfolge ist fast egal (Runde 2: 3 Gold-Paare verloren).
3. **Halbordnung mit Überspringen.**
   - Idee: Ein Stratum gilt nur dann als „stärker“, wenn es in jeder Eigenschaft mindestens so gut ist. Ist ein Stratum gescheitert, werden alle schwächeren übersprungen.
   - Problem: Es überspringt zu viel und verliert Gold-Paare, weil Rolle und Listenlänge nicht zuverlässig mit der Trefferquote fallen. Statt Überspringen höchstens eine Probe von 10 Einheiten.
4. **Vorsichtiger Abbruch.**
   - Idee: Aufgehört wird erst, wenn die Trefferquote auch im günstigsten Fall zu niedrig wäre (obere Vertrauensgrenze).
   - Nachteil: Es läuft deutlich länger (Runde 2: 3646 statt 1425 Einheiten) und widerspricht damit „lieber zu früh“.
5. **Hergeleitete Regel (Empfehlung).**
   - Jedes Stratum bekommt mindestens 10 Einheiten, das ist zugleich die Probe.
   - Danach wird nach jeder Einheit geprüft. Aufgehört wird, wenn die Trefferquote unter eine von zwei Grenzen fällt:
     - unter das Doppelte der Fehlalarmrate: Dann ist schon jeder zweite Treffer ein Fehlalarm, und das Stratum liefert mehr falsche als richtige Paare.
     - unter 1/k: Für ein Paar wären mehr als k Richteraufrufe nötig. k ist eine Preisentscheidung, z. B. k = 10.
   - Bild: Goldwaschen. Weiterziehen, wenn es zu selten glänzt, um sich zu lohnen, oder wenn das meiste Glänzende wohl Katzengold ist.
   - Simulation Runde 2: 916 statt 7148 Einheiten, Präzision 0,94 statt 0,53, 8 Gold-Paare verloren.
   - Robust: Übersieht der Richter viele echte Partner, stört das nicht; er hört dann nur etwas früher auf. Gefährlich ist eine stark unterschätzte Fehlalarmrate (4-fach: Runde 2 kippt).
6. **Woher die Fehlalarmrate kommt** (ohne Gold):
   - Rauschboden: In den schwächsten Strata gibt es fast nichts zu finden. Ihre Trefferquote zeigt also, wie hoch die Fehlalarmrate höchstens ist. Der Lauf misst das selbst mit, und man nimmt den eher hohen Wert.
   - Kontrolleinheiten: zertifizierte Ankerpaare, bei denen der richtige Partner aus der Liste entfernt wurde, zufällig eingestreut. Setzt der Richter trotzdem einen Partner aus der Liste, war das ein Fehlalarm. So erfasst man auch die „verlockenden“ falschen Kandidaten in starken Strata, die der Rauschboden nicht zeigt.
   - Mehrfachurteile desselben Richters taugen weniger, weil er dieselben Fehler wiederholt.
7. **Dreifachbeurteilung der mutual-Paare abschaffen** (1 statt 3 Einheiten pro Paar; Runde 1: 1500 statt 3282 Einheiten). Danach wird auch Idee 3 eine Probe statt eines Überspringens.

Nachtlauf 27./28.11. (echte Richter, Mistral):
- Starke Strata liefern wie erwartet. Die schwachen liefern weit weniger als simuliert (0–10 % statt 30–40 %).
- An den Foci im Gold: 160 von 161 richtig, wenn der Partner in der Liste stand.
- show_entities wird in etwa der Hälfte der Läufe genutzt.

Skripte (Scripts/om_orchestrator/claude_scripts):
- simulate_stratum_orders.py: Ideen 1–4
- simulate_stop_rule.py: Ideen 5–6
- judge_strata_walk.py: Nachtlauf
