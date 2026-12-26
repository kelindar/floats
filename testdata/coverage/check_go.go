// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root

// Command check_go measures short-circuit MC/DC in floats and its internal packages.
// Run from the module root on amd64 with AVX2, F16C, FMA and AVX-512F/BW/VNNI.
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
)

func must(err error) {
	if err != nil {
		panic(err)
	}
}

type decision struct {
	location   string
	conditions int
	seen       [512]bool
}

var decisions []decision

// A trace contains two bits per condition (00 skipped, 01 false, 10 true).
// Append the final decision as the least significant bit.
func (d *decision) witness(i int) (int, int, bool) {
	for a, seen := range d.seen {
		if !seen || a&1 != 0 {
			continue
		}
		for b, hit := range d.seen {
			if !hit || b&1 == 0 {
				continue
			}
			valid := true
			for j := 0; j < d.conditions; j++ {
				x, y := (a>>(2*j+1))&3, (b>>(2*j+1))&3
				if j == i {
					valid = x != 0 && y != 0 && x != y
				} else {
					valid = x == 0 || y == 0 || x == y
				}
				if !valid {
					break
				}
			}
			if valid {
				return a, b, true
			}
		}
	}
	return 0, 0, false
}

func (d *decision) trace(v int) string {
	var s strings.Builder
	for i := range d.conditions {
		s.WriteByte("-FT"[(v>>(2*i+1))&3])
	}
	return fmt.Sprintf("%s=%c", s.String(), "FT"[v&1])
}

// Instrument explicit source predicates in an overlay. A local trace keeps
// nested calls independent. Each operand still runs once, in Go evaluation order.
func instrument(path string) []byte {
	src, err := os.ReadFile(path)
	must(err)
	fs := token.NewFileSet()
	file, err := parser.ParseFile(fs, path, src, 0)
	must(err)
	offset := func(p token.Pos) int { return fs.Position(p).Offset }
	var out bytes.Buffer
	start := 0
	bare := map[ast.Expr]bool{}
	ast.Inspect(file, func(n ast.Node) bool {
		switch stmt := n.(type) {
		case *ast.IfStmt:
			bare[ast.Unparen(stmt.Cond)] = true
		case *ast.ForStmt:
			if stmt.Cond != nil {
				bare[ast.Unparen(stmt.Cond)] = true
			}
		}
		e, ok := n.(ast.Expr)
		if !ok {
			return true
		}
		switch x := e.(type) {
		case *ast.BinaryExpr:
			switch x.Op {
			case token.LAND, token.LOR, token.EQL, token.NEQ, token.LEQ, token.GEQ, token.LSS, token.GTR:
			default:
				return true
			}
		case *ast.UnaryExpr:
			if x.Op != token.NOT {
				return true
			}
		case *ast.Ident, *ast.CallExpr, *ast.SelectorExpr:
			if !bare[x] {
				return true
			}
		default:
			return true
		}
		d := decision{location: fs.Position(e.Pos()).String()}
		var expand func(ast.Expr) string
		expand = func(v ast.Expr) string {
			v = ast.Unparen(v)
			if u, ok := v.(*ast.UnaryExpr); ok && u.Op == token.NOT {
				return "!(" + expand(u.X) + ")"
			}
			if b, ok := v.(*ast.BinaryExpr); ok && (b.Op == token.LAND || b.Op == token.LOR) {
				return "(" + expand(b.X) + b.Op.String() + expand(b.Y) + ")"
			}
			d.conditions++
			if d.conditions > 4 {
				panic("increase trace storage for " + d.location)
			}
			return fmt.Sprintf("mcCondition(&mcBits,%d,(%s))", d.conditions-1, src[offset(v.Pos()):offset(v.End())])
		}
		out.Write(src[start:offset(e.Pos())])
		fmt.Fprintf(&out, "func() bool { var mcBits int; mcResult := %s; return mcRecord(%d,mcBits,mcResult) }()", expand(e), len(decisions))
		decisions = append(decisions, d)
		start = offset(e.End())
		return false
	})
	out.Write(src[start:])
	return out.Bytes()
}

const recorder = `package %s
var MCSeen [%d][512]bool
func mcCondition(bits *int,i int,value bool)bool{
 code:=1
 if value{code=2}
 *bits |= code<<(2*i)
 return value
}
func mcRecord(id,bits int,value bool)bool{
 bits<<=1
 if value{bits++}
 MCSeen[id][bits]=true
 return value
}
`
const reporter = `package floats
import ("os";"testing";"encoding/json";%s)
func TestMain(m *testing.M) {
 code:=m.Run()
 var hits [][2]int
 for _,seen:=range [][][512]bool{MCSeen[:],%s}{
 for i,row:=range seen{
 for j,hit:=range row{if hit{hits=append(hits,[2]int{i,j})}}
 }
 }
 data,err:=json.Marshal(hits)
 if err!=nil{panic(err)}
 if err=os.WriteFile(os.Getenv("MC_REPORT"),data,0600);err!=nil{panic(err)}
 os.Exit(code)
}
`

func main() {
	if runtime.GOARCH != "amd64" {
		panic("run this coverage matrix on amd64")
	}
	dir, err := os.MkdirTemp("", "floats-mcdc")
	must(err)
	defer os.RemoveAll(dir)
	root, err := os.Getwd()
	must(err)
	overlay := map[string]string{}
	add := func(name string, src []byte) {
		p := filepath.Join(dir, name)
		must(os.MkdirAll(filepath.Dir(p), 0755))
		must(os.WriteFile(p, src, 0600))
		overlay[filepath.Join(root, name)] = p
	}
	// Give each package a local recorder with global decision IDs. The
	// root test binary collects all traces, including package initialization.
	list, err := exec.Command("go", "list", "-json", "./...").Output()
	must(err)
	var imports, traces strings.Builder
	packages := json.NewDecoder(bytes.NewReader(list))
	for packages.More() {
		var pkg struct {
			Dir, Name, ImportPath string
			GoFiles               []string
		}
		must(packages.Decode(&pkg))
		rel, err := filepath.Rel(root, pkg.Dir)
		must(err)
		start := len(decisions)
		for _, file := range pkg.GoFiles {
			name := filepath.Join(rel, file)
			add(name, instrument(name))
		}
		if rel != "." {
			if start == len(decisions) {
				continue
			}
			fmt.Fprintf(&imports, "p%d %q;", start, pkg.ImportPath)
			fmt.Fprintf(&traces, "p%d.MCSeen[:],", start)
		}
		add(filepath.Join(rel, "mc_runtime.go"), []byte(fmt.Sprintf(recorder, pkg.Name, len(decisions))))
	}
	add("mc_runtime_test.go", []byte(fmt.Sprintf(reporter, imports.String(), traces.String())))
	mapping, err := json.Marshal(map[string]any{"Replace": overlay})
	must(err)
	config := filepath.Join(dir, "overlay.json")
	must(os.WriteFile(config, mapping, 0600))
	bin := filepath.Join(dir, "suite")
	build := exec.Command("go", "test", "-c", "-overlay", config, "-o", bin, ".")
	build.Stdout, build.Stderr = os.Stdout, os.Stderr
	must(build.Run())
	report := filepath.Join(dir, "hits")
	for _, mode := range []string{"", "cpu.avx2=off", "cpu.f16c=off", "cpu.avx512f=off", "cpu.avx512bw=off", "cpu.avx512vnni=off", "cpu.fma=off"} {
		cmd := exec.Command(bin, "-test.parallel=1")
		cmd.Env = append(os.Environ(), "GODEBUG="+mode, "MC_REPORT="+report)
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		must(cmd.Run())
		data, err := os.ReadFile(report)
		must(err)
		var hits [][2]int
		must(json.Unmarshal(data, &hits))
		for _, h := range hits {
			decisions[h[0]].seen[h[1]] = true
		}
	}
	total, covered := 0, 0
	for _, d := range decisions {
		for i := range d.conditions {
			total++
			a, b, ok := d.witness(i)
			if ok {
				covered++
				fmt.Printf("%s condition %d  %s  %s\n", d.location, i+1, d.trace(a), d.trace(b))
			} else {
				fmt.Printf("MISSING %s condition %d\n", d.location, i+1)
			}
		}
	}
	fmt.Printf("Go MC/DC: %d/%d conditions in %d decisions\n", covered, total, len(decisions))
	if covered != total || total == 0 {
		panic("incomplete MC/DC")
	}
}
