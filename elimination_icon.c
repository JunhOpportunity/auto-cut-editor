/* Locate the white elimination icon within the red player notification. */
#include <stdint.h>
#include <stdlib.h>

#define MAX_HITS 12

typedef struct {
    int x;
    int y;
    int score;
    uint64_t signature;
} AlertHit;

static const uint8_t *pixel(const uint8_t *frame, int width, int x, int y) {
    return frame + (y * width + x) * 3;
}

static int red(const uint8_t *p) {
    return p[0] >= 100 && p[0] - p[1] >= 32 && p[0] - p[2] >= 19;
}

static int white(const uint8_t *p) {
    return p[0] >= 150 && p[1] >= 135 && p[2] >= 130 &&
           p[0] - p[1] < 52 && p[0] - p[2] < 52;
}

/* Sample the name's bright pixels relative to the icon, independent of HUD color. */
static int solid_red(const uint8_t *p) {
    return red(p) && !white(p);
}

static uint64_t name_signature(const uint8_t *frame, int width, int x, int y) {
    uint64_t signature = 0;
    for (int row = 0; row < 4; row++) {
        for (int col = 0; col < 16; col++) {
            int lit = 0;
            for (int dy = 0; dy < 3; dy++) {
                for (int dx = 0; dx < 4; dx++) {
                    lit += white(pixel(frame, width, x + 29 + col * 4 + dx, y + 3 + row * 3 + dy));
                }
            }
            signature = (signature << 1) | (lit >= 4);
        }
    }
    return signature;
}

int find_elimination_icons(const uint8_t *frame, int width, int height, AlertHit *hits) {
    int count = 0;
    if (width != 512 || height < 154) {
        return 0;
    }
    /* The notification is centered. Its icon is to the left of the name. */
    for (int y = 80; y <= height - 28; y += 2) {
        for (int x = 62; x <= 224; x += 2) {
            if (!white(pixel(frame, width, x + 8, y + 6)) ||
                !solid_red(pixel(frame, width, x - 5, y + 6)) ||
                !solid_red(pixel(frame, width, x + 8, y - 3))) {
                continue;
            }
            int body = 0;
            for (int dy = 2; dy <= 14; dy += 3) {
                for (int dx = 3; dx <= 14; dx += 3) {
                    body += white(pixel(frame, width, x + dx, y + dy));
                }
            }
            if (body < 16) {
                continue;
            }

            int margin = 0;
            for (int dx = 0; dx <= 29; dx += 4) {
                margin += solid_red(pixel(frame, width, x + dx, y - 3));
                margin += solid_red(pixel(frame, width, x + dx, y + 21));
            }
            for (int dy = 0; dy <= 19; dy += 3) {
                margin += solid_red(pixel(frame, width, x - 5, y + dy));
            }
            if (margin < 18) {
                continue;
            }

            int corners = solid_red(pixel(frame, width, x + 2, y + 18)) +
                          solid_red(pixel(frame, width, x + 15, y + 18)) +
                          solid_red(pixel(frame, width, x + 4, y + 20)) +
                          solid_red(pixel(frame, width, x + 13, y + 20));
            int jaw = white(pixel(frame, width, x + 8, y + 16)) +
                      white(pixel(frame, width, x + 9, y + 18));
            if (corners < 3 || !jaw) {
                continue;
            }

            /* The title is centered on screen and lies on a single red strip. */
            const int right = width - x + 9;
            int top_red = 0, bottom_red = 0, changed = 0, points = 0;
            for (int dx = x - 4; dx <= right; dx += 8) {
                int top = solid_red(pixel(frame, width, dx, y - 3));
                int bottom = solid_red(pixel(frame, width, dx, y + 21));
                top_red += top;
                bottom_red += bottom;
                changed += top && !solid_red(pixel(frame, width, dx, y - 9));
                changed += bottom && !solid_red(pixel(frame, width, dx, y + 27));
                points++;
            }
            if (top_red * 4 < points * 3 || bottom_red * 4 < points * 3 ||
                changed * 3 < points) {
                continue;
            }
            uint64_t signature = name_signature(frame, width, x, y);
            int name_ink = __builtin_popcountll(signature);
            if (name_ink < 3 || name_ink > 45) {
                continue;
            }

            int score = body * 2 + margin + corners * 3 + jaw * 2;
            int near = -1;
            for (int i = 0; i < count; i++) {
                if (abs(hits[i].x - x) < 20 && abs(hits[i].y - y) < 18) {
                    near = i;
                    break;
                }
            }
            if (near >= 0 && hits[near].score >= score) {
                continue;
            }
            if (near < 0) {
                if (count == MAX_HITS) {
                    continue;
                }
                near = count++;
            }
            hits[near] = (AlertHit){x, y, score, signature};
        }
    }
    return count;
}
