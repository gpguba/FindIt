package com.gerf.findit.core;

import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import org.junit.Test;

/**
 * This code also runs on Android, whose java.util.regex is ICU: it throws on these flags
 * (that's what broke Florence-2 and Live on phones while the desktop tests passed).
 */
public class AndroidCompatTest {
    @Test public void noRegexFlagsAndroidRejects() throws IOException {
        List<String> bad = new ArrayList<>();
        try (Stream<Path> files = Files.walk(Paths.get("src/main/java"))) {
            for (Path p : (Iterable<Path>) files.filter(f -> f.toString().endsWith(".java"))::iterator) {
                String s = new String(Files.readAllBytes(p), StandardCharsets.UTF_8);
                for (String flag : new String[]{"Pattern.UNICODE_CHARACTER_CLASS", "Pattern.CANON_EQ", "(?U)"})
                    if (s.contains(flag)) bad.add(p.getFileName() + ": " + flag);
            }
        }
        assertTrue("Android can't compile these: " + bad, bad.isEmpty());
    }
}
