"""
Tests for Shikayat.   Run with:   python -m unittest -v

Part 1 tests each NLP function on its own (one test class per syllabus module).
Part 2 starts the real web server and walks through the whole citizen -> government flow.
"""

import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer

# Use a throwaway database so tests never touch real data.
TEST_DB = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["DATABASE_FILE"] = TEST_DB

import shikayat  # noqa: E402  (must be imported after DATABASE_FILE is set)

shikayat.setup_database()
MODEL = shikayat.train_classifier()


# ===========================================================================
# PART 1 - NLP functions
# ===========================================================================

class TestModule1WordLevel(unittest.TestCase):

    def test_tokenize_lowercases_and_drops_punctuation(self):
        self.assertEqual(shikayat.tokenize("Pot-hole near 5th Block!!"),
                         ["pot", "hole", "near", "5th", "block"])

    def test_edit_distance(self):
        self.assertEqual(shikayat.edit_distance("garbge", "garbage"), 1)    # one insertion
        self.assertEqual(shikayat.edit_distance("kitten", "sitting"), 3)    # classic textbook example
        self.assertEqual(shikayat.edit_distance("same", "same"), 0)

    def test_spelling_errors_are_corrected(self):
        fixes = shikayat.preprocess("garbge not colected and drainge overflowng")["fixes"]
        self.assertIn(("garbge", "garbage"), fixes)
        self.assertIn(("colected", "collected"), fixes)
        self.assertIn(("drainge", "drainage"), fixes)
        self.assertIn(("overflowng", "overflowing"), fixes)

    def test_correct_words_and_place_names_are_left_alone(self):
        fixes = shikayat.preprocess("no water for three days near Silk Board, my parents are suffering")["fixes"]
        self.assertEqual(fixes, [])

    def test_stop_words_removed(self):
        self.assertEqual(shikayat.remove_stop_words(["the", "road", "is", "broken"]), ["road", "broken"])

    def test_stemming_groups_word_forms(self):
        self.assertEqual(set(shikayat.stem(["flooding", "flooded", "floods"])), {"flood"})


class TestModule2NGrams(unittest.TestCase):

    def test_bigrams(self):
        self.assertEqual(shikayat.ngrams(["street", "light", "broken"], 2), ["street light", "light broken"])

    def test_trending_issues_counts_each_complaint_once(self):
        texts = ["street light broken near park", "street light off again street light",
                 "garbage on road"]
        trends = dict(shikayat.trending_issues(texts))
        self.assertEqual(trends.get("street light"), 2)


class TestModule3Semantics(unittest.TestCase):

    def test_classifier_routes_demo_complaints(self):
        expected = ["electricity", "garbage", "water", "streetlight", "roads", "water"]
        for text, department in zip(shikayat.DEMO_COMPLAINTS, expected):
            with self.subTest(text=text):
                self.assertEqual(shikayat.classify_department(MODEL, text)[0], department)

    def test_classifier_handles_spelling_mistakes(self):
        self.assertEqual(shikayat.classify_department(MODEL, "electrcity gone, transfomer sparking")[0],
                         "electricity")

    def test_cosine_similarity_finds_duplicates_only(self):
        others = [(1, "streetlight not working near the bus stop"),
                  (2, "garbage not collected for a week")]
        matches = shikayat.find_similar("street light near bus stop is not working", others)
        self.assertEqual([cid for cid, _ in matches], [1])


class TestModule4Extraction(unittest.TestCase):

    def test_location_and_pin(self):
        self.assertEqual(shikayat.extract_location("garbage in Jayanagar 4th Block 560041 stinks"),
                         "Jayanagar 4th Block, PIN 560041")
        self.assertEqual(shikayat.extract_location("light is off"), "Not mentioned")

    def test_duration(self):
        self.assertEqual(shikayat.find_duration_in_days("no water for three days"), 3)
        self.assertEqual(shikayat.find_duration_in_days("garbage for 2 weeks"), 14)
        self.assertEqual(shikayat.find_duration_in_days("since last night"), 1)

    def test_urgency_levels(self):
        self.assertEqual(shikayat.detect_urgency("wire sparking and kids play there")[0], "HIGH")
        self.assertEqual(shikayat.detect_urgency("no water for 3 days")[0], "MEDIUM")
        self.assertEqual(shikayat.detect_urgency("lamp flickering")[0], "LOW")

    def test_search_uses_stemming_and_ranks_best_first(self):
        complaints = [{"id": 1, "text": "road flooded after rain"},
                      {"id": 2, "text": "drain flooding the road badly, flood everywhere"},
                      {"id": 3, "text": "streetlight not working"}]
        results = [c["id"] for c in shikayat.search_complaints("floods", complaints)]
        self.assertEqual(set(results), {1, 2})   # 'floods' matches 'flooded' and 'flooding'
        self.assertNotIn(3, results)


# ===========================================================================
# PART 2 - full end-to-end flow through the real web server
# ===========================================================================

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # so tests can inspect the redirect itself


class TestEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        shikayat.MODEL = MODEL
        cls.server = ThreadingHTTPServer(("localhost", 0), shikayat.ShikayatServer)  # port 0 = any free port
        cls.base = f"http://localhost:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, data=None, cookie=None):
        """Returns (status, headers, body). Does not follow redirects."""
        body = urllib.parse.urlencode(data).encode() if data else None
        req = urllib.request.Request(self.base + path, data=body)
        if cookie:
            req.add_header("Cookie", cookie)
        try:
            resp = urllib.request.build_opener(NoRedirect).open(req)
            return resp.status, resp.headers, resp.read().decode()
        except urllib.error.HTTPError as err:
            return err.code, err.headers, err.read().decode()

    def test_full_citizen_to_government_flow(self):
        # 1. Citizen submits a complaint -> redirected to their complaint page
        status, headers, _ = self.request("/citizen/submit", {
            "text": "Transformer near Byrasandra Bus Stop sparking since last night, kids play there",
            "name": "Faisal", "phone": "9000000000"})
        self.assertEqual(status, 303)
        complaint_id = int(headers["Location"].split("=")[1])
        ref = shikayat.reference_id(complaint_id)

        _, _, page = self.request(f"/citizen/complaint?id={complaint_id}")
        self.assertIn(ref, page)
        self.assertIn("BESCOM", page)
        self.assertIn("This looks dangerous", page)

        # 2. Tracking by reference number works, unknown numbers don't crash
        status, headers, _ = self.request(f"/citizen/track?ref={ref.lower()}")
        self.assertEqual(headers["Location"], f"/citizen/complaint?id={complaint_id}")
        self.assertIn("No complaint found", self.request("/citizen/track?ref=SHK-9999")[2])

        # 3. Letter downloads as a file
        _, headers, letter = self.request(f"/download?id={complaint_id}")
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertIn("Faisal", letter)

        # 4. Government side is locked without login; wrong password is rejected
        self.assertIn("Officer login", self.request("/gov")[2])
        self.assertIn("Wrong password", self.request("/gov/login", {"password": "nope"})[2])

        # 5. Officer logs in and sees the complaint
        _, headers, _ = self.request("/gov/login", {"password": shikayat.GOV_PASSWORD})
        cookie = headers["Set-Cookie"].split(";")[0]
        self.assertIn(ref, self.request("/gov", cookie=cookie)[2])
        self.assertIn(ref, self.request("/gov?q=transformer+sparks", cookie=cookie)[2])  # search

        # 6. Officer updates status and replies -> citizen sees it
        self.request("/gov/update", {"id": complaint_id, "status": "In Progress",
                                     "remark": "Lineman dispatched."}, cookie=cookie)
        page = self.request(f"/citizen/complaint?id={complaint_id}")[2]
        self.assertIn("In Progress", page)
        self.assertIn("Lineman dispatched.", page)

        # 7. Officer reassigns -> stored as a training correction
        self.request("/gov/reassign", {"id": complaint_id, "department": "streetlight"}, cookie=cookie)
        self.assertEqual(shikayat.get_complaint(complaint_id)["department"], "streetlight")
        self.assertEqual(len(shikayat.all_training_examples()), len(shikayat.TRAINING_DATA) + 1)

        # 8. Logging out clears the login cookie and locks the government side again
        _, headers, _ = self.request("/gov/logout", cookie=cookie)
        self.assertIn("Max-Age=0", headers["Set-Cookie"])
        self.assertIn("Officer login", self.request("/gov")[2])

    def test_duplicate_complaints_are_linked(self):
        first = self.request("/citizen/submit", {"text": "garbage not collected for a week near Lalbagh Gate"})
        first_id = int(first[1]["Location"].split("=")[1])
        second = self.request("/citizen/submit", {"text": "garbage has not been collected near Lalbagh Gate for 7 days"})
        second_id = int(second[1]["Location"].split("=")[1])
        page = self.request(f"/citizen/complaint?id={second_id}")[2]
        self.assertIn(shikayat.reference_id(first_id), page)

    def test_unknown_page_is_404(self):
        self.assertEqual(self.request("/does-not-exist")[0], 404)


# ===========================================================================
# PART 3 - the WSGI entry point that Vercel (or gunicorn) runs
# ===========================================================================

class TestWSGIApp(unittest.TestCase):

    def call(self, method, path, data=None, cookie=""):
        """Call app.app the way a WSGI server does. Returns (status code, headers dict, body)."""
        import io
        from wsgiref.util import setup_testing_defaults
        import app as entry

        path, _, query = path.partition("?")
        body = urllib.parse.urlencode(data).encode() if data else b""
        environ = {"REQUEST_METHOD": method, "PATH_INFO": path, "QUERY_STRING": query,
                   "CONTENT_LENGTH": str(len(body)), "wsgi.input": io.BytesIO(body), "HTTP_COOKIE": cookie}
        setup_testing_defaults(environ)
        result = {}
        def start_response(status, headers):
            result["status"], result["headers"] = int(status.split()[0]), dict(headers)
        content = b"".join(entry.app(environ, start_response)).decode()
        return result["status"], result["headers"], content

    def test_wsgi_full_flow(self):
        status, _, page = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Report civic problems", page)

        status, headers, _ = self.call("POST", "/citizen/submit",
                                       {"text": "no water supply for three days near Silk Board"})
        self.assertEqual(status, 303)
        complaint_id = int(headers["Location"].split("=")[1])
        status, _, page = self.call("GET", f"/citizen/complaint?id={complaint_id}")
        self.assertEqual(status, 200)
        self.assertIn("BWSSB", page)

        _, headers, _ = self.call("POST", "/gov/login", {"password": shikayat.GOV_PASSWORD})
        cookie = headers["Set-Cookie"].split(";")[0]
        self.assertIn(shikayat.reference_id(complaint_id), self.call("GET", "/gov", cookie=cookie)[2])

        self.assertEqual(self.call("HEAD", "/")[0], 200)
        self.assertEqual(self.call("GET", "/nope")[0], 404)
        self.assertEqual(self.call("POST", "/gov/update", {"id": "abc", "status": "Open"}, cookie=cookie)[0], 303)


if __name__ == "__main__":
    unittest.main()
