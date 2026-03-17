import openreview
import json


client = openreview.Client(
    baseurl='https://api.openreview.net',
    username='hys97waf@rhrk.uni-kl.de',
    password='Infotech123#'
)

with open('data/test/papers_without_rebuttals.json') as f:
    papers = json.load(f)

first_paper = papers[0]

forum_id = first_paper['paper_id']

# Fetch the submission note
notes = client.get_notes(forum=forum_id)

# Usually the first note is the original submission
submission = notes[0]

content = submission.content

print(content.keys())