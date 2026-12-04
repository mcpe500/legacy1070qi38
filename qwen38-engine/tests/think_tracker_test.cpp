// Unit test for the think tracker: the closing tag can be split across generated pieces, and a reply that ends inside the
// block (max_tokens reached, client gone) must be reported as open so the server can close it (issue #100).
#include <cstdio>
#include <string>

#include "stop_filter.hpp"

static int fails = 0;

static void check(const char * name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++fails;
}

int main() {
    {   // thinking off: never open
        ThinkTracker tt(false);
        tt.feed("hello");
        check("thinking off stays closed", !tt.open());
    }
    {   // thinking on, no closing tag yet
        ThinkTracker tt(true);
        tt.feed("Pengguna meminta: sebutkan 10 kota");
        check("open while the block runs", tt.open());
    }
    {   // the closing tag arrives in one piece
        ThinkTracker tt(true);
        tt.feed("bla bla</think>\n\n");
        check("closed when the tag arrives", !tt.open());
    }
    {   // the closing tag is split across pieces
        ThinkTracker tt(true);
        tt.feed("bla bla</thi");
        check("still open after a partial tag", tt.open());
        tt.feed("nk>");
        check("closed when the split tag completes", !tt.open());
    }
    {   // a long text keeps the tail, so a tag split at the buffer edge is still found
        ThinkTracker tt(true);
        tt.feed(std::string(200, 'x'));
        tt.feed("</thin");
        check("still open after a long text", tt.open());
        tt.feed("k>");
        check("closed after the tail completes the tag", !tt.open());
    }
    {   // a closed block stays closed
        ThinkTracker tt(true);
        tt.feed("</think>");
        tt.feed("more text");
        check("closed stays closed", !tt.open());
    }
    {   // the close tag helper
        check("close tag text", std::string(ThinkTracker::close_tag()) == "</think>");
    }
    std::printf("%s\n", fails == 0 ? "all checks passed" : "FAILURES");
    return fails == 0 ? 0 : 1;
}
