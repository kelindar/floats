// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

package main

import "testing"

func TestWitness(t *testing.T) {
	// Trace bits from high to low are B, A, result for A && B.
	var d decision
	d.conditions = 2
	d.seen[0b00_01_0] = true // F-
	d.seen[0b10_10_1] = true // TT
	check := func(i int, want bool) {
		t.Helper()
		if _, _, ok := d.witness(i); ok != want {
			t.Fatalf("condition %d: got %t, want %t", i, ok, want)
		}
	}
	check(0, true)
	check(1, false)          // A short-circuited, so B hasn't been false.
	d.seen[0b01_10_0] = true // TF
	check(1, true)
	// A different result alone does not prove independence if both
	// evaluated inputs changed.
	d.seen = [512]bool{}
	d.seen[0b01_01_0] = true
	d.seen[0b10_10_1] = true
	check(0, false)
	check(1, false)
}
