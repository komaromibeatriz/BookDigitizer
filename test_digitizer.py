import unittest
from unittest.mock import patch

import cv2
import numpy as np

from config import PAGE_HEIGHT, PAGE_WIDTH
from export import reading_text
from gesture import fingertip
from ocr import Word, _retry_word, read_page, sentence_at, sentences
from vision import detect_pages, flatten_page, flatten_point


class ScanTests(unittest.TestCase):
    def test_shadowed_spread(self):
        image = np.full((900, 720, 3), 70, np.uint8)
        left = np.int32([[40, 145], [354, 185], [365, 696], [66, 680]])
        right = np.int32([[354, 185], [654, 150], [680, 715], [365, 696]])
        cv2.fillConvexPoly(image, left, (175, 175, 175))
        cv2.fillConvexPoly(image, right, (240, 240, 240))
        quads, _ = detect_pages(image)
        self.assertEqual(len(quads), 2)
        for observed, expected in zip(quads, (left, right)):
            np.testing.assert_allclose(observed, expected, atol=6)

    def test_curved_print_and_fingertip_use_same_coordinates(self):
        page = np.full((PAGE_HEIGHT, PAGE_WIDTH, 3), 230, np.uint8)
        xs = np.arange(170, PAGE_WIDTH - 160, 24)
        u = 2*xs/PAGE_WIDTH - 1
        for y in range(250, PAGE_HEIGHT - 200, 65):
            ys = np.rint(y + 34*u*u + (y/PAGE_HEIGHT - .5)*60*u).astype(int)
            for x, bottom in zip(xs, ys):
                cv2.rectangle(page, (x, bottom-26), (x+10, bottom), (30, 30, 30), -1)
        flat, correction = flatten_page(page)
        self.assertIsNotNone(correction)
        for x, bottom in zip(xs, ys):
            mapped = flatten_point((x+5, bottom), correction)[1]
            self.assertAlmostEqual(mapped, y, delta=4)
            actual = np.flatnonzero(flat[:, x+5, 0] < 120)[-1]
            self.assertAlmostEqual(actual, mapped, delta=2)

    def test_sparse_page_keeps_perspective_coordinates(self):
        page = np.full((600, 400, 3), 210, np.uint8)
        _, correction = flatten_page(page)
        self.assertIsNone(correction)
        self.assertEqual(flatten_point((20, 90), correction), (20, 90))

    @patch("ocr.pytesseract.image_to_data")
    @patch("ocr.pytesseract.image_to_string", return_value="42")
    def test_decorated_page_number_is_not_read_as_body(self, number, data):
        page = np.full((PAGE_HEIGHT, PAGE_WIDTH, 3), 255, np.uint8)
        y = int(PAGE_HEIGHT*.94)
        cv2.putText(page, "- 42 -", (685, y), 0, 1, (0, 0, 0), 2)
        data.return_value = dict(text=["—", "12"], conf=[72, 81], block_num=[1, 1],
                                 par_num=[1, 1], line_num=[1, 1], left=[690, 725],
                                 top=[y-10, y-22], width=[20, 24], height=[2, 22])
        self.assertEqual([w.text for w in read_page(page)], ["42"])


class RecognitionTests(unittest.TestCase):
    @patch("ocr.pytesseract.image_to_data")
    def test_word_retry_needs_better_confidence_and_agreement(self, data):
        image = np.full((150, 200), 255, np.uint8)
        word = Word("fal]", 30, 50, 60, 25, (1, 1, 1), 71)
        data.return_value = dict(text=["fail", "fall"], conf=[98, 68])
        _retry_word(image, word)
        self.assertEqual(word.text, "fal]")
        data.return_value = dict(text=["fall"], conf=[96])
        _retry_word(image, word)
        self.assertEqual(word.text, "fall")

    def test_rejoin_line_breaks_keep_internal_hyphens(self):
        words = [Word("multi-", 300, 30, 90, 24, (1, 1, 1)),
                 Word("ple", 50, 80, 45, 24, (1, 1, 2)),
                 Word("well-known", 115, 80, 185, 24, (1, 1, 2)),
                 Word("examples.", 315, 80, 155, 24, (1, 1, 2))]
        self.assertEqual(reading_text(words), "multiple well-known examples.")


class PointingTests(unittest.TestCase):
    def test_tip_on_nail_is_refined_to_visible_edge(self):
        frame = np.full((200, 200, 3), 220, np.uint8)
        frame[90:, 85:115] = (165, 175, 222)
        points = np.zeros((21, 2), np.float32)
        points[8], points[7] = (100, 103), (100, 143)
        np.testing.assert_allclose(fingertip(frame, points), (100, 90), atol=1)

    def test_choose_line_above_then_sentence_at_x(self):
        words = [Word("First.", 20, 50, 90, 24, (1, 1, 1)),
                 Word("Next.", 130, 50, 95, 24, (1, 1, 1)),
                 Word("Covered.", 70, 90, 120, 27, (1, 1, 2))]
        groups = sentences(words)
        self.assertEqual(sentence_at(words, groups, (85, 95)), 0)
        self.assertEqual(sentence_at(words, groups, (160, 95)), 1)
        self.assertEqual(sentence_at(words, groups, (160, 128)), 2)
        self.assertIsNone(sentence_at(words, groups, (100, 40)))
        self.assertIsNone(sentence_at(words, groups, (700, 90)))

    def test_dialogue_tag_stays_with_question(self):
        words = [Word(t, i*100, 50, 80, 24, (1, 1, 1)) for i,t in
                 enumerate(["“Ready?”", "Alex", "asked.", "“Yes.”"])]
        self.assertEqual(sentences(words), [[0, 1, 2], [3]])


if __name__ == "__main__":
    unittest.main()
