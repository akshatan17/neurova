"""
Made-up accounts and two finished analyses, so the app has something to show on first run.
Everything here is fictional. Set NEUROVA_DEMO=0 to start with an empty database.
"""
import json
import os

from .auth import hash_password
from .database import Access, Session, Study, User

DEMO_PASSWORD = "Neurova-demo-2026"

# To rename the demo people, change only the names in the first column, then delete the data/
# folder and start the app again. Leave the emails exactly as they are: the code below and the
# tests lo  ok people up by email, so a changed or mistyped email stops the app from starting.
PEOPLE = [
    ("Jane Doe",     "akshata@neurova.demo", "patient"),      # has two results and shares with the clinician
    ("Avani Kurup",         "avani@neurova.demo",   "patient"),      # starts empty; not shown on the sign-in page
    ("Dr. John Doe",   "aahana@neurova.demo",  "clinician"),
    ("Site Administrator",  "admin@neurova.demo",   "admin"),
]


def add_demo_data():
    if os.environ.get("NEUROVA_DEMO", "1") == "0":
        return
    with Session() as db:
        if db.query(User).count():
            return                                           # only on a brand-new database
        hashed = hash_password(DEMO_PASSWORD)
        users = {email: User(name=name, email=email, password_hash=hashed, role=role) for name, email, role in PEOPLE}
        db.add_all(users.values())
        db.flush()
        akshata, aahana = users["akshata@neurova.demo"], users["aahana@neurova.demo"]
        db.add(Access(patient_id=akshata.id, clinician_id=aahana.id))      # Akshata already shares with Dr. Sharma
        db.commit()

        # Run the two models once on sample files so Akshata has results waiting.
        from . import mri, sleep                              # imported here so the models load only when needed
        samples = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")
        scan = mri.analyze(open(os.path.join(samples, "mri", "glioma_1.jpg"), "rb").read())
        night = sleep.analyze(open(os.path.join(samples, "sleep", "night.edf"), "rb").read(),
                              json.load(open(os.path.join(samples, "sleep", "night.expert.json"))))
        db.add(Study(patient_id=akshata.id, uploaded_by=akshata.id, kind="mri", title="Brain MRI · held-out test image.jpg",
                     headline=scan["headline"], needs_review=scan["needs_review"],
                     result_json=json.dumps(scan)))
        db.add(Study(patient_id=akshata.id, uploaded_by=akshata.id, kind="sleep", title="Sleep EEG · Sleep-EDF held-out night.edf",
                     headline=night["headline"], needs_review=True, result_json=json.dumps(night)))
        db.commit()
