package com.gerf.findit.core;

import org.junit.Assume;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/** Locates the models/test data downloaded by CI (FINDIT_MODELS); tests skip if absent. */
final class TestFiles {
    static File dir() {
        String d = System.getProperty("findit.models", "");
        Assume.assumeTrue("FINDIT_MODELS not set", !d.isEmpty());
        return new File(d);
    }

    static File need(String rel) {
        File f = new File(dir(), rel);
        Assume.assumeTrue("missing " + f, f.isFile());
        return f;
    }

    static String text(String rel) throws Exception {
        return new String(Files.readAllBytes(need(rel).toPath()), StandardCharsets.UTF_8);
    }

    /** COCO val2017 #39769 ground truth (from the DETR model card example). */
    static final String[] GT_LABELS = {"cat", "cat", "remote", "remote"};
    static final float[][] GT = {
            {13.24f, 52.05f, 314.02f, 470.93f}, {345.4f, 23.85f, 640.37f, 368.72f},
            {40.16f, 70.81f, 175.55f, 117.98f}, {333.24f, 72.55f, 368.33f, 187.66f}};
}
