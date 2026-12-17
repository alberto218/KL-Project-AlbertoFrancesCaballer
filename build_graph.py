import json
from rdflib import Graph, Namespace, Literal, URIRef
from rdflib.namespace import RDFS

ex = Namespace("http://example.org/football/")

with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

g = Graph()
g.bind("ex", ex)

for item in data:
    uri = URIRef(item["uri"])
    g.add((uri, RDFS.label, Literal(item["player"])))
    g.add((uri, ex.playsFor, Literal(item["ctx"])))
    g.add((uri, ex.type, Literal(item["type"])))

g.serialize("graph.ttl", format="turtle")
print("Graph built:", len(data))