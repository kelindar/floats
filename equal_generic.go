// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

//go:build (!amd64 && !arm64) || noasm

package floats

func equalVector([]byte, []byte, int, int) (int, bool) { return 0, true }
