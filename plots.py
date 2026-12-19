import numpy as np

import matplotlib.pyplot as plt
plt.rcParams['text.usetex'] = True
from matplotlib.widgets import Slider
from matplotlib.patches import Polygon
from matplotlib.collections import PolyCollection
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

lw = 2
fontsize_legend = 18

def Table(save_path = None):
	paths = [
		"../results/t36/",
		"../results/t42/",
		"../results/t03/",
		"../results/t05/",
		"../results/t07/",
		"../results/t13/",
		"../results/t15/",
		"../results/t17/",
		"../results/t19/",
		"../results/t33/",
		"../results/t34/"
	]
	
	names = [
		"tetrahedron04",
		"tetrahedron05",
		"tetrahedron06",
		"tetrahedron07",
		"cube08A",
		"cube09B",
		"cube10D",
		"cube11C",
		"cube12B",
		"cube13",
		"cube14"
	]

	titles = [
		"04 faces",
		"05 faces",
		"06 faces",
		"07 faces",
		"08 faces",
		"09 faces",
		"10 faces",
		"11 faces",
		"12 faces",
		"13 faces",
		"14 faces",
	]

	y = []
	ball_value = np.pi**2 * (4.0*np.pi/3.0)**(2.0/3.0)
	for tt, pt, nm in zip(titles, paths, names):
		mtx = np.load(pt + "Dir" + str(3) + "D_" + nm + "_indi.npy")
		ratio = mtx[-1, 10]
		y.append(ratio)
		print(tt + f" : {np.round(ratio, 5)}")
	
	print("Ball=", ball_value)

	faces = list(range(4, 15))

	# Academic style
	plt.rcParams.update({
		"font.family": "serif",
		"mathtext.fontset": "stix",
		"font.size": 12
	})

	fig, ax = plt.subplots(figsize=(7, 4.5))

	# Main curve (discrete x-axis)
	ax.plot(faces, y, marker='o', linestyle='-', linewidth=1.8,
			label=r'Optimal Polyhedra')

	# Horizontal reference line (Ball)
	ax.axhline(ball_value,
			color='black',
			linestyle='--',
			linewidth=1.8,
			label=r'Ball')

	# Axis formatting (important part)
	ax.set_xticks(faces)
	ax.set_xticklabels([f"{f:2d}" for f in faces])

	# Labels
	ax.set_xlabel(r'Number of facets $|\mathcal{K}|$')
	#ax.set_ylabel(r'Ratios $\lambda(P^*)|P^*|^{2/3}$')

	# Grid (academic style)
	ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.7)

	# Legend
	ax.legend(frameon=False)

	plt.tight_layout()
	plt.show()

	if save_path:
		fig.savefig(save_path, dpi = 300)
	plt.close(fig)



def PlotAllRatios():
	paths = [
		"../results/t36/",
		"../results/t01/",
		"../results/t03/",
		"../results/t05/",
		"../results/t07/",
		"../results/t13/",
		"../results/t15/",
		"../results/t17/",
		"../results/t19/",
		"../results/t33/",
		"../results/t34/"
	]
	
	names = [
		"tetrahedron04",
		"tetrahedron05",
		"tetrahedron06",
		"tetrahedron07",
		"cube08A",
		"cube09B",
		"cube10D",
		"cube11C",
		"cube12B",
		"cube13",
		"cube14"
	]

	titles = [
		r"$4$",
		r"$5$",
		r"$6$",
		r"$7$",
		r"$8$",
		r"$9$",
		r"$10$",
		r"$11$",
		r"$12$",
		r"$13$",
		r"$14$",
	]

	colors = [
		"#4f27b5",
		"#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
		"#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"
	]
	fig, axs = plt.subplots(1, figsize = (12, 8))
	for tt, pt, nm, c in zip(titles, paths, names, colors):
		mtx = np.load(pt + "Dir" + str(3) + "D_" + nm + "_indi.npy")
		k = np.arange(mtx.shape[0])
		axs.plot(k, mtx[:, 10], color=c, lw = lw, label = tt)
	
	plt.legend(title = r'$|\mathcal{K}|$', fontsize = 14, title_fontsize=14)
	
	axs.plot([0, 1500], [25.64635, 25.64635], c = 'k', lw = 1.5*lw)
	axs.set_ylabel(r'$\lambda(\Omega^i) |\Omega^i|^{2/3}$', fontsize=14)
	axs.set_xlabel(r'$i$')
	#axs.set_ylim([25, 50])
	#axs.set_xscale('log')
	#axs.set_yscale('log')
	#axs.set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	fig.tight_layout()
	axs.grid()
	plt.show()


def PlotRatio(phl, path, prob, dim, save_path = None):
	mtx = np.load(path + prob + str(dim) + "D_" + phl["name"] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	if prob == "Dir":
		title = "Dirichlet ratio"
		lb = r'$\lambda(P^i) |P^i|^{2/3}$'
	elif prob == "Neu":
		title = "Neumann ratio"
		lb = r'$\mu(\Omega^i) |\Omega^i|^{2/3}$'
	elif prob == "Rob":
		title = "Robin ratio"
		lb = r'$\lambda_{1}(\Omega^i) |\Omega^k|^{2/3}$'
	
	fig, axs = plt.subplots(1, figsize = (4, 4))
	#axs.set_title(title)
	axs.plot(k, mtx[:, 10], c = 'black', lw = lw, label =lb)
	axs.set_xlabel(r'$i$')
	axs.legend(fontsize = fontsize_legend)
	axs.grid()
	
	fig.tight_layout()
	plt.show()

	if save_path:
		fig.savefig(save_path, dpi = 300)
	plt.close(fig)

def PlotGaps(save_path=None):
	paths = [
		"../results/t01/",
		"../results/t03/",
		"../results/t05/",
		"../results/t07/",
		"../results/t13/",
		"../results/t15/",
		"../results/t17/",
		"../results/t19/",
		"../results/t33/",
		"../results/t34/"
	]
	
	names = [
		"tetrahedron05",
		"tetrahedron06",
		"tetrahedron07",
		"cube08A",
		"cube09B",
		"cube10D",
		"cube11C",
		"cube12B",
		"cube13",
		"cube14"
	]
	
	
	fig, axs = plt.subplots(5, 2, figsize = (9, 12))
	lw = 1
	fontsize_legend = 14
	lb1 = r'$| \nabla_{r} \mathcal{L}(r^i,s^i,l^i,m^i) |$'
	lb2 = r'$\rho^{-1}|l^i - m^i|$'
	
	mtx = np.load(paths[0] + "Dir" + str(3) + "D_" + names[0] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[0, 0].set_title(r'$\left|\mathcal{K}\right| = 5$')
	axs[0, 0].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[0, 0].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[0, 0].set_yscale("log")
	axs[0, 0].set_ylim([1e-7, 10])
	axs[0, 0].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[0, 0].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[0, 0].grid()

	mtx = np.load(paths[1] + "Dir" + str(3) + "D_" + names[1] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[0, 1].set_title(r'$\left|\mathcal{K}\right| = 6$')
	axs[0, 1].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[0, 1].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[0, 1].set_yscale("log")
	axs[0, 1].set_ylim([1e-7, 10])
	axs[0, 1].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[0, 1].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[0, 1].grid()

	mtx = np.load(paths[2] + "Dir" + str(3) + "D_" + names[2] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[1, 0].set_title(r'$\left|\mathcal{K}\right| = 7$')
	axs[1, 0].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[1, 0].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[1, 0].set_yscale("log")
	axs[1, 0].set_ylim([1e-7, 10])
	axs[1, 0].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[1, 0].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[1, 0].grid()

	mtx = np.load(paths[3] + "Dir" + str(3) + "D_" + names[3] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[1, 1].set_title(r'$\left|\mathcal{K}\right| = 8$')
	axs[1, 1].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[1, 1].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[1, 1].set_yscale("log")
	axs[1, 1].set_ylim([1e-7, 10])
	axs[1, 1].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[1, 1].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[1, 1].grid()

	mtx = np.load(paths[4] + "Dir" + str(3) + "D_" + names[4] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[2, 0].set_title(r'$\left|\mathcal{K}\right| = 9$')
	axs[2, 0].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[2, 0].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[2, 0].set_yscale("log")
	axs[2, 0].set_ylim([1e-7, 10])
	axs[2, 0].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[2, 0].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[2, 0].grid()

	mtx = np.load(paths[5] + "Dir" + str(3) + "D_" + names[5] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[2, 1].set_title(r'$\left|\mathcal{K}\right| = 10$')
	axs[2, 1].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[2, 1].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[2, 1].set_yscale("log")
	axs[2, 1].set_ylim([1e-7, 10])
	axs[2, 1].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[2, 1].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[2, 1].grid()

	mtx = np.load(paths[6] + "Dir" + str(3) + "D_" + names[6] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[3, 0].set_title(r'$\left|\mathcal{K}\right| = 11$')
	axs[3, 0].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[3, 0].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[3, 0].set_xlabel(r'$i$')
	axs[3, 0].set_yscale("log")
	axs[3, 0].set_ylim([1e-7, 10])
	axs[3, 0].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[3, 0].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[3, 0].grid()

	mtx = np.load(paths[7] + "Dir" + str(3) + "D_" + names[7] + "_indi.npy")
	k = np.arange(mtx.shape[0])

	axs[3, 1].set_title(r'$\left|\mathcal{K}\right| = 12$')
	axs[3, 1].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[3, 1].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[3, 1].set_xlabel(r'$i$')
	axs[3, 1].set_yscale("log")
	axs[3, 1].set_ylim([1e-7, 10])
	axs[3, 1].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[3, 1].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[3, 1].grid()

	mtx = np.load(paths[8] + "Dir" + str(3) + "D_" + names[8] + "_indi.npy")
	k = np.arange(mtx.shape[0])
	axs[4, 0].set_title(r'$\left|\mathcal{K}\right| = 13$')
	axs[4, 0].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[4, 0].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[4, 0].set_xlabel(r'$i$')
	axs[4, 0].set_yscale("log")
	axs[4, 0].set_ylim([1e-7, 10])
	axs[4, 0].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[4, 0].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[4, 0].grid()

	mtx = np.load(paths[9] + "Dir" + str(3) + "D_" + names[9] + "_indi.npy")
	k = np.arange(mtx.shape[0])
	axs[4, 1].set_title(r'$\left|\mathcal{K}\right| = 14$')
	axs[4, 1].plot(k, mtx[:, 5], c = 'black', lw = lw)
	axs[4, 1].plot(k, mtx[:, 6], c = 'grey', lw = lw)
	axs[4, 1].set_xlabel(r'$i$')
	axs[4, 1].set_yscale("log")
	axs[4, 1].set_ylim([1e-7, 10])
	axs[4, 1].set_yticks(ticks = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
	axs[4, 1].set_xticks(ticks = [0, 250, 500, 750, 1000, 1250, 1500])
	axs[4, 1].grid()

	fig.tight_layout()
	plt.show()
	if save_path:
		fig.savefig(save_path, dpi = 300)

def PlotPLsummary(phl, path, prob, dim, save_path = None):
	mtx = np.load(path + prob + str(dim) + "D_" + phl["name"] + "_indi.npy")
	k = np.arange(1, mtx.shape[0] + 1)
	
	#
	# plt.rcParams['text.usetex'] = True
	plt.rcParams.update({
		"text.usetex": True,
		"text.latex.preamble": r"\usepackage{mathrsfs}"
	})
	
	lb = r'$\mathscr{L}(r^i,s^i,l^i,m^i)$'
	fig, axs = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
	
	axs[0].set_title("Lagrangian functional")
	axs[0].plot(k, mtx[:, 0], c = 'black', lw = lw, label = lb)
	axs[0].set_xlabel("")
	axs[0].legend(fontsize = fontsize_legend)
	axs[0].grid()
	axs[0].tick_params(labelbottom=False)
	
	axs[1].set_title("Primal and dual variables")
	axs[1].plot(k, mtx[:, 1], c = 'black', lw = lw, label = r'$|r^i|$')
	axs[1].plot(k, mtx[:, 4], c = 'gray', lw = lw, label = r'$|s^i|$')
	axs[1].plot(k, mtx[:, 2], c = 'black', lw = lw, label = r'$|l^i|$', linestyle = 'dashed')
	axs[1].plot(k, mtx[:, 3], c = 'gray', lw = lw, label = r'$|m^i|$', linestyle = 'dashed')
	axs[1].set_xlabel("")
	axs[1].legend(fontsize = fontsize_legend, loc="upper right")
	axs[1].grid()
	axs[1].tick_params(labelbottom=False)
	
	lb1 = r'$| \nabla_{r} \mathscr{L}(r^i,s^i,l^i,m^i) |$'
	lb2 = r'$\rho^{-1}|l^i - m^i|$'
	axs[2].set_title("Optimality and feasibility gaps")
	axs[2].plot(k, mtx[:, 5], c = 'black', lw = lw, label = lb1)
	axs[2].plot(k, mtx[:, 6], c = 'grey', lw = lw, label = lb2)
	axs[2].set_xlabel(r'$i$')
	axs[2].set_yscale("log")
	axs[2].legend(fontsize = fontsize_legend)
	axs[2].grid()
	
	fig.tight_layout()
	plt.show()
	
	if save_path:
		fig.savefig(save_path)

def SubPlot3DContinuous(fig, rows, cols, idx, verts, clrs, lts, az, el, i=-1, eps = False):
	ax = fig.add_subplot(rows, cols, idx, projection='3d')
	ax.add_collection3d(Poly3DCollection(verts, edgecolors='k', \
		facecolor = clrs, linewidths = 1.5, alpha = 0.9))
	ax.set(xlim=lts[0], ylim=lts[1], zlim=lts[2])
	ax.set_aspect('equal', 'box')
	ax.set_axis_off()
	ax.view_init(azim=az, elev = el)
	if i > -1:
		ax.text2D(0.5, 0.85, rf"$i = {i}$", ha='center', transform=ax.transAxes, fontsize=20, fontfamily='monospace')
	if eps: ax.set_rasterized(True)

def Plot3D_5iter(phl, path, prob, lims, iterations, allim, azlim, save_path = None):
	
	bwcls = ['#f0f0f0','#d9d9d9','#bdbdbd','#969696','#737373','#525252','#252525']
	bwcls = ['#eff3ff','#3182bd','#c6dbef','#6baed6', '#9ecae1','#08519c']
	bwcls = 3*bwcls
	fig = plt.figure(figsize = (12.5, 2.5))
	fig.subplots_adjust(left=-0.025, bottom=-0.1, right=1.025, top=1.05, wspace=-0.1, hspace=-0.1)
	vxfc = np.load(path + prob + "3D_" + phl["name"] + "_vxfc.npy", allow_pickle=True)
	
	colors = bwcls[:phl["K"]]
	lts = [lims, lims, lims]
	ncols = 5
	el = np.linspace(allim[0], allim[1], ncols)
	az = np.linspace(azlim[0], azlim[1], ncols)
	
	for k in range(ncols):
		verts = [[vx for vx in fc] for fc in vxfc[iterations[k]]]
		SubPlot3DContinuous(fig, 1, ncols, k+1, verts, colors, lts, az[k], el[k], iterations[k], eps = True)
	
	plt.show()
	if save_path:
		fig.savefig(save_path)
	
	plt.close(fig)

def PrintVertices(i, phl, path, prob, dim = 3):

	factor = 10.0*7.0**(1./3.)
	mtx = np.load(path + prob + str(dim) + "D_" + phl["name"] + "_indi.npy")
	print(f"> Max of FEs = {np.max(mtx[:, 9][:])}")
	print(f"> Ratio = {mtx[:, 10][i]}")
	print(f"> Ratio (Mean previous 15) = {np.mean([mtx[:, 10][i-j] for j in range(15)])}")

	#print("> vertices:")
	print("type,"+'"PD.Shape.CSV"')
	print("name,"+f'"{phl["name"]}"')

	vert = np.load(path + prob + "3D_" + phl["name"] + "_vert.npy", allow_pickle=True)
	matriz = vert[i]
	for j, m in enumerate(matriz):
		v = m
		#print("v"+str(j+1)+" = Point({" + str(v[0]) + ", " + str(v[1]) + ", " + str(v[2]) + "})")
		print("v," + str(factor*v[0]) + "," + str(factor*v[1]) + "," + str(factor*v[2]))
	
	vxfc = np.load(path + prob + "3D_" + phl["name"] + "_vxfc.npy", allow_pickle=True)
	listas_a_convertir = vxfc[i]

	listas_con_indices = []
	for lista in listas_a_convertir:
		indices = [np.where((matriz == fila).all(axis=1))[0][0] for fila in lista]
		listas_con_indices.append(indices)
	
	#print("> facets:")
	for i, lista in enumerate(listas_con_indices, start=1):
		# vs = np.array(lista, dtype=np.int8) + 1
		# formatted = " = Polygon({" + ", ".join(f"v{i}" for i in vs) + "})"
		# print( f"f{i}" + formatted)
		print("f,"+",".join(f"{i}" for i in np.array(lista, dtype=np.int8)))

	
	
