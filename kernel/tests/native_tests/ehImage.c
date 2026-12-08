/* ehImage.c — a SECOND image, holding its own copies of the type descriptors.
 *
 * The Data Science Group, LLC (c) 2026
 * Designed and Authored by Brian Haughton
 * SPDX-License-Identifier: MIT
 *
 * Built as `libehimage.dylib` and linked by `ehDriver`. Its symbols resolve
 * `ev_panic` and `ev_type_hash` back to the executable at load time, so there is
 * exactly ONE personality in the process and TWO definitions of every
 * descriptor — which is the situation §5.2 of `try-panic-recover-design.md`
 * designs for, and the one a pointer comparison cannot survive.
 *
 * `libENVZN` is already a dylib, so an `Error` raised in the kernel and caught
 * in a module is this scenario in production, today. E10 is not a hypothetical.
 */
#include "../../native/EV_personality.h"

#include <stddef.h>

/* This image's OWN copies. Same names, same content, different addresses. */
static EvType image_error;
static EvType image_math;
static int built = 0;

static void build_once(void)
{
    if (built) {
        return;
    }
    image_error = (EvType){ev_type_hash("ENVZN:Error"), "ENVZN:Error", NULL};
    image_math = (EvType){ev_type_hash("ENVZN:MathError"), "ENVZN:MathError", &image_error};
    built = 1;
}

const EvType *ev_image_error_type(void)
{
    build_once();
    return &image_error;
}

_Noreturn void ev_image_raise_math(void)
{
    build_once();
    ev_panic(&image_math, NULL);
}
